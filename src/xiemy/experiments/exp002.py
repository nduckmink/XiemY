"""EXP-002: linear probe on frozen image embeddings.

The image model stays unchanged. For each attribute we train a small logistic-regression
"head" on top of its embeddings and compare it with zero-shot on the same held-out test images.
Run through scripts/run_exp002_linear_probe.py or notebooks/02-exp002-linear-probe-kaggle.ipynb.
"""

from __future__ import annotations

import json
import time
import traceback
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from xiemy.eval.metrics import accuracy, macro_f1, per_class_f1
from xiemy.experiments.exp001 import TARGETS, load_images
from xiemy.models.zeroshot import label_embeddings, predict
from xiemy.taxonomy import EVAL_ATTRIBUTES

C_GRID = (0.1, 1.0, 10.0)


def embed_streaming(encoder, paths: list[str], batch_size: int = 32) -> tuple[np.ndarray, list[int], float]:
    """Load and encode images batch by batch so thousands of images never sit in memory.

    Returns embeddings, indices (into paths) of images that loaded, and images per second.
    """
    chunks, ok_all, n_done = [], [], 0
    start = time.perf_counter()
    for b in range(0, len(paths), batch_size):
        images, ok = load_images(paths[b : b + batch_size])
        if images:
            chunks.append(encoder.encode_images(images))
            ok_all += [b + i for i in ok]
            n_done += len(images)
        if (b // batch_size) % 20 == 0:
            print(f"  {b + len(paths[b : b + batch_size])}/{len(paths)} images", flush=True)
    elapsed = time.perf_counter() - start
    emb = np.concatenate(chunks) if chunks else np.zeros((0, 0), np.float32)
    return emb, ok_all, n_done / max(elapsed, 1e-9)


def split_train_test(df: pd.DataFrame, test_frac: float = 0.2, seed: int = 42) -> np.ndarray:
    """Boolean mask of test rows, stratified by category so every category appears in both."""
    rng = np.random.default_rng(seed)
    is_test = np.zeros(len(df), dtype=bool)
    for idx in df.groupby("category").indices.values():
        idx = rng.permutation(idx)
        n_test = round(len(idx) * test_frac)
        if len(idx) >= 2:
            n_test = min(max(n_test, 1), len(idx) - 1)
        else:
            n_test = 0
        is_test[idx[:n_test]] = True
    return is_test


def train_probe(x: np.ndarray, y: list[str], seed: int = 42):
    """Logistic regression with balanced class weights; C picked by 3-fold CV on macro F1."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold

    base = LogisticRegression(max_iter=2000, class_weight="balanced")
    counts = pd.Series(y).value_counts()
    n_splits = int(min(3, counts.min()))
    if n_splits < 2:
        return base.set_params(C=1.0).fit(x, y)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    search = GridSearchCV(base, {"C": list(C_GRID)}, scoring="f1_macro", cv=cv)
    return search.fit(x, y).best_estimator_


def score(y_true: list[str], y_pred: list[str]) -> dict:
    return {
        "macro_f1": round(macro_f1(y_true, y_pred), 4),
        "accuracy": round(accuracy(y_true, y_pred), 4),
        "per_class_f1": {k: round(v, 4) for k, v in per_class_f1(y_true, y_pred).items()},
    }


def evaluate_model(df: pd.DataFrame, emb: np.ndarray, is_test: np.ndarray, encoder, seed: int = 42):
    """Zero-shot vs linear probe for every attribute, on the same test rows.

    Returns result rows and the trained heads {attribute: {"classes", "coef", "intercept", "C"}}.
    """
    rows, heads = [], {}
    for attr in EVAL_ATTRIBUTES:
        has = df[attr].notna().values
        train, test = has & ~is_test, has & is_test
        y_train, y_test = list(df.loc[train, attr]), list(df.loc[test, attr])
        if not y_test or len(set(y_train)) < 2:
            continue

        labels, lab_emb = label_embeddings(encoder, attr)
        zs_pred = predict(emb[test], labels, lab_emb)

        clf = train_probe(emb[train], y_train, seed)
        lp_pred = list(clf.predict(emb[test]))
        heads[attr] = {
            "classes": [str(c) for c in clf.classes_],
            "coef": clf.coef_.tolist(),
            "intercept": clf.intercept_.tolist(),
            "C": float(clf.C),
        }
        for method, pred in (("zero-shot", zs_pred), ("linear-probe", lp_pred)):
            rows.append({"attribute": attr, "method": method, "n_train": len(y_train),
                         "n_test": len(y_test), **score(y_test, pred)})
    return rows, heads


def run(
    df: pd.DataFrame,
    model_keys: list[str],
    out_dir: str | Path,
    encoder_factory: Callable,
    device: str = "auto",
    batch_size: int = 32,
    test_frac: float = 0.2,
    seed: int = 42,
) -> pd.DataFrame:
    from xiemy.models.encoders import MODELS

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results, per_class, failures = [], {}, {}
    for key in model_keys:
        print(f"== {key}", flush=True)
        try:
            enc = encoder_factory(key, device)
            emb, ok, ips = embed_streaming(enc, list(df["image_path"]), batch_size)
            if not ok:
                raise RuntimeError("No images could be loaded. Check the dataset path.")
            sub = df.iloc[ok].reset_index(drop=True)
            is_test = split_train_test(sub, test_frac, seed)
            np.save(out / f"emb_{key}.npy", emb)
            sub.assign(is_test=is_test).to_csv(out / f"sample_{key}.csv", index=False)

            rows, heads = evaluate_model(sub, emb, is_test, enc, seed)
            (out / f"heads_{key}.json").write_text(json.dumps(heads))
            spec = MODELS.get(key)
            for r in rows:
                per_class[f"{key}/{r['attribute']}/{r['method']}"] = r.pop("per_class_f1")
                results.append({"model": key, "family": spec.family if spec else "",
                                "approx_params_m": spec.approx_params_m if spec else None,
                                **r, "images_per_sec": round(ips, 1)})
            del enc
        except Exception as e:  # noqa: BLE001 - keep going so one broken model does not lose the others
            failures[key] = f"{type(e).__name__}: {e}"
            traceback.print_exc()

    table = pd.DataFrame(results)
    table.to_csv(out / "results.csv", index=False)
    (out / "per_class_f1.json").write_text(json.dumps(per_class, indent=2))
    (out / "summary.md").write_text(summary_markdown(table, failures))
    return table


def summary_markdown(table: pd.DataFrame, failures: dict) -> str:
    lines = ["# EXP-002 results: zero-shot vs linear probe", ""]
    if not table.empty:
        t = table.assign(row=table["model"] + " / " + table["method"])
        pivot = t.pivot(index="row", columns="attribute", values="macro_f1")
        pivot = pivot[[a for a in EVAL_ATTRIBUTES if a in pivot.columns]]
        lines += ["## Macro F1 on held-out test images", "", pivot.to_markdown(), ""]
        n = table.drop_duplicates(["model", "attribute"]).groupby("attribute")[["n_train", "n_test"]].max()
        lines += ["Images per attribute (train / test): "
                  + ", ".join(f"{a}={n.loc[a, 'n_train']}/{n.loc[a, 'n_test']}" for a in n.index), ""]
        speed = table.groupby("model")[["approx_params_m", "images_per_sec"]].first()
        lines += ["## Size and speed (embedding step)", "", speed.to_markdown(), ""]
        lines += ["Targets (end of Q2): " + ", ".join(f"{k} >= {v}" for k, v in TARGETS.items()), ""]
    if failures:
        lines += ["## Models that failed", ""] + [f"- {k}: {v}" for k, v in failures.items()] + [""]
    return "\n".join(lines)
