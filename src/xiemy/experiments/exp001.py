"""EXP-001: zero-shot attribute extraction with small image-text models.

Run through scripts/run_exp001_zeroshot.py or notebooks/01-exp001-zeroshot-kaggle.ipynb.
"""

from __future__ import annotations

import json
import time
import traceback
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from xiemy.eval.metrics import accuracy, macro_f1, per_class_f1
from xiemy.models.zeroshot import label_embeddings, predict
from xiemy.taxonomy import EVAL_ATTRIBUTES

# Reference targets from docs/decisions/step-0.md (end goal of Q2, not expected from zero-shot).
TARGETS = {"category": 0.90, "color": 0.75, "pattern": 0.65, "style": 0.65}


def load_images(paths: list[str], max_side: int = 384) -> tuple[list[Image.Image], list[int]]:
    """Open images as RGB, shrunk so the longest side is at most max_side.

    The models only look at 224 px, and the full Kaggle dataset has ~1800x2400 photos, so
    keeping originals for 1,000 images would need over 10 GB of RAM.
    Returns the images and the indices that loaded.
    """
    images, ok = [], []
    for i, p in enumerate(paths):
        try:
            with Image.open(p) as im:
                im.draft("RGB", (max_side, max_side))  # fast JPEG downscale while decoding
                im = im.convert("RGB")
                im.thumbnail((max_side, max_side))
                images.append(im)
            ok.append(i)
        except (FileNotFoundError, OSError):
            continue
    return images, ok


def encode_all(encoder, images: list, batch_size: int = 32) -> tuple[np.ndarray, float]:
    """Encode images in batches. Returns embeddings and images per second."""
    start = time.perf_counter()
    chunks = [encoder.encode_images(images[i : i + batch_size]) for i in range(0, len(images), batch_size)]
    elapsed = time.perf_counter() - start
    return np.concatenate(chunks), len(images) / max(elapsed, 1e-9)


def evaluate(df: pd.DataFrame, image_emb: np.ndarray, encoder) -> tuple[list[dict], pd.DataFrame]:
    """Score every attribute. df rows must align with image_emb rows."""
    rows, preds = [], pd.DataFrame({"id": df["id"].values})
    for attr in EVAL_ATTRIBUTES:
        labels, lab_emb = label_embeddings(encoder, attr)
        pred = predict(image_emb, labels, lab_emb)
        preds[f"{attr}_pred"] = pred
        mask = df[attr].notna().values
        y_true = list(df.loc[mask, attr])
        y_pred = [p for p, m in zip(pred, mask) if m]
        rows.append(
            {
                "attribute": attr,
                "n": len(y_true),
                "macro_f1": round(macro_f1(y_true, y_pred), 4),
                "accuracy": round(accuracy(y_true, y_pred), 4),
                "per_class_f1": {k: round(v, 4) for k, v in per_class_f1(y_true, y_pred).items()},
            }
        )
    return rows, preds


def run(
    df: pd.DataFrame,
    model_keys: list[str],
    out_dir: str | Path,
    encoder_factory: Callable,
    device: str = "auto",
    batch_size: int = 32,
    cpu_speed_images: int = 64,
) -> pd.DataFrame:
    """Run EXP-001 on an already sampled dataframe. Returns the results table."""
    from xiemy.models.encoders import MODELS

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Loading {len(df)} images...")
    images, ok = load_images(list(df["image_path"]))
    df = df.iloc[ok].reset_index(drop=True)
    if df.empty:
        raise RuntimeError("No images could be loaded. Check the dataset path.")
    df.to_csv(out / "sample.csv", index=False)
    print(f"Loaded {len(df)} images")

    results, per_class, failures = [], {}, {}
    for key in model_keys:
        print(f"== {key}")
        try:
            enc = encoder_factory(key, device)
            emb, ips = encode_all(enc, images, batch_size)
            np.save(out / f"emb_{key}.npy", emb)
            rows, preds = evaluate(df, emb, enc)
            preds.to_csv(out / f"pred_{key}.csv", index=False)

            cpu_ips = None
            if cpu_speed_images:
                cpu_enc = enc if getattr(enc, "device", "cpu") == "cpu" else encoder_factory(key, "cpu")
                _, cpu_ips = encode_all(cpu_enc, images[:cpu_speed_images], batch_size=16)
                del cpu_enc

            spec = MODELS.get(key)
            for r in rows:
                per_class[f"{key}/{r['attribute']}"] = r.pop("per_class_f1")
                results.append(
                    {
                        "model": key,
                        "family": spec.family if spec else "",
                        "approx_params_m": spec.approx_params_m if spec else None,
                        **r,
                        "images_per_sec": round(ips, 1),
                        "cpu_images_per_sec": round(cpu_ips, 1) if cpu_ips else None,
                    }
                )
            del enc
        except Exception as e:  # noqa: BLE001 - keep going so one broken model does not lose the others
            failures[key] = f"{type(e).__name__}: {e}"
            traceback.print_exc()

    table = pd.DataFrame(results)
    table.to_csv(out / "results.csv", index=False)
    (out / "per_class_f1.json").write_text(json.dumps(per_class, indent=2))
    (out / "summary.md").write_text(summary_markdown(table, failures, len(df)))
    return table


def summary_markdown(table: pd.DataFrame, failures: dict, n_images: int) -> str:
    lines = [f"# EXP-001 results ({n_images} images)", ""]
    if not table.empty:
        pivot = table.pivot(index="model", columns="attribute", values="macro_f1")
        pivot = pivot[[a for a in EVAL_ATTRIBUTES if a in pivot.columns]]
        lines += ["## Macro F1", "", pivot.to_markdown(), ""]
        n = table.groupby("attribute")["n"].first()
        lines += ["Images with a label per attribute: " + ", ".join(f"{a}={n[a]}" for a in n.index), ""]
        speed = table.groupby("model")[["approx_params_m", "images_per_sec", "cpu_images_per_sec"]].first()
        lines += ["## Size and speed", "", speed.to_markdown(), ""]
        lines += ["Targets (end of Q2, after linear probe/LoRA): "
                  + ", ".join(f"{k} >= {v}" for k, v in TARGETS.items()), ""]
    if failures:
        lines += ["## Models that failed", ""] + [f"- {k}: {v}" for k, v in failures.items()] + [""]
    return "\n".join(lines)
