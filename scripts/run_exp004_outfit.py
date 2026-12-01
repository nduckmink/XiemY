"""Run EXP-004 (Outfit engine: which clothes go together).

Example (Kaggle):
    python scripts/run_exp004_outfit.py --config configs/exp-004-outfit-compat.yaml \
        --data-dir /kaggle/input --out /kaggle/working/exp004

To skip the slow image step, point --reuse-dir at a folder holding emb_image.npy, emb_text.npy
and items.csv from an earlier EXP-004 run.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from xiemy.data.polyvore import (
    download_metadata,
    find_image_root,
    find_metadata,
    load_items,
    sample_outfits,
)
from xiemy.experiments.exp004 import run
from xiemy.models.encoders import load_encoder


def find_cached(root: Path):
    for emb in sorted(root.rglob("emb_image.npy")):
        text, items = emb.with_name("emb_text.npy"), emb.with_name("items.csv")
        if text.exists() and items.exists():
            return emb, text, items
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp-004-outfit-compat.yaml")
    ap.add_argument("--data-dir", help="Folder containing the Polyvore images (searched)")
    ap.add_argument("--meta-dir", help="Folder with train_no_dup.json etc. (optional)")
    ap.add_argument("--out", help="Output folder")
    ap.add_argument("--max-train-outfits", type=int)
    ap.add_argument("--max-test-outfits", type=int)
    ap.add_argument("--device", help="auto, cpu or cuda")
    ap.add_argument("--reuse-dir", help="Folder with embeddings from an earlier run (optional)")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("data_dir", "meta_dir", "out", "max_train_outfits", "max_test_outfits", "device"):
        val = getattr(args, key)
        if val is not None:
            cfg[key] = val
    seed = int(cfg.get("seed", 42))
    out = Path(cfg["out"])

    meta_dir = Path(cfg["meta_dir"]) if cfg.get("meta_dir") else find_metadata(cfg["data_dir"])
    if meta_dir is None:
        meta_dir = download_metadata(Path(tempfile.gettempdir()) / "polyvore_meta")
    print(f"Polyvore metadata: {meta_dir}")
    items = load_items(meta_dir)
    print(f"Eligible items (tops, bottoms, outerwear, shoes): {len(items)} in "
          f"{items['set_id'].nunique()} outfits; menswear-friendly outfits: "
          f"{items.loc[items['menswear'], 'set_id'].nunique()}")

    heads = None
    if cfg.get("heads") and Path(cfg["heads"]).exists():
        heads = json.loads(Path(cfg["heads"]).read_text())
        print(f"Attribute heads: {cfg['heads']}")
    else:
        print("No attribute heads found; running image/text variants only")

    cached = find_cached(Path(args.reuse_dir)) if args.reuse_dir else None
    if cached:
        prev = pd.read_csv(cached[2], dtype={"set_id": str})
        print(f"Reusing {len(prev)} embeddings from {cached[0].parent}")
        tables = run(prev, out, cfg["model"], heads=heads, seed=seed,
                     cached=(np.load(cached[0]), np.load(cached[1])))
    else:
        train = sample_outfits(items, "train", cfg.get("max_train_outfits"), seed)
        test = sample_outfits(items, ("valid", "test"), cfg.get("max_test_outfits"), seed)
        sample = pd.concat([train, test], ignore_index=True)
        probe = list(sample["set_id"].drop_duplicates()[:200])
        found = find_image_root(cfg["data_dir"], probe)
        if found is None:
            raise SystemExit(
                f"Could not find Polyvore images under {cfg['data_dir']}. On Kaggle, add the "
                "dataset 'maryland-polyvore-images' (dnepozitek) with Add Input.")
        root, ext = found
        print(f"Images: {root} (*.{ext})")
        sample["image_path"] = [str(root / s / f"{i}.{ext}") for s, i in
                                zip(sample["set_id"], sample["index"])]
        print(f"Sampled {sample['set_id'].nunique()} outfits, {len(sample)} items "
              f"(train {len(train)}, held out {len(test)})")
        tables = run(sample, out, cfg["model"], encoder_factory=load_encoder, heads=heads,
                     device=cfg.get("device", "auto"), batch_size=int(cfg.get("batch_size", 32)),
                     seed=seed)
    print(tables.to_string(index=False))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
