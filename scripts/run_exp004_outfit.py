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
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from xiemy.data.polyvore import (
    download_metadata,
    find_flat_image_dir,
    find_image_root,
    find_metadata,
    find_outfits_metadata,
    load_items,
    load_outfits_items,
    relabel_menswear,
    sample_outfits,
)
from xiemy.experiments.exp004 import run
from xiemy.models.encoders import load_encoder


def find_cached(root: Path):
    """Folder with emb_image.npy + items.csv (emb_text.npy optional); skips big image folders."""
    for dirpath, dirnames, filenames in os.walk(root):
        if {"emb_image.npy", "items.csv"} <= set(filenames):
            d = Path(dirpath)
            text = d / "emb_text.npy"
            return d / "emb_image.npy", (text if text.exists() else None), d / "items.csv"
        if len(filenames) > 1000:
            dirnames[:] = []
        dirnames[:] = [d for d in dirnames if not d.isdigit() and d != "images"]
    return None


def show_inputs(root: str, depth: int = 2) -> None:
    """Print the top of the input folder so a wrong dataset is easy to spot in the log."""
    base = Path(root)
    if not base.exists():
        return
    print(f"Contents of {root}:")
    for p in sorted(base.iterdir()):
        print(f"  {p.name}/" if p.is_dir() else f"  {p.name}")
        if p.is_dir() and depth > 1:
            kids = sorted(p.iterdir())
            for k in kids[:8]:
                print(f"    {k.name}{'/' if k.is_dir() else ''}")
            if len(kids) > 8:
                print(f"    ... ({len(kids)} entries)")


def _split_sample(items, cfg, seed):
    train = sample_outfits(items, "train", cfg.get("max_train_outfits"), seed)
    test = sample_outfits(items, ("valid", "test"), cfg.get("max_test_outfits"), seed)
    print(f"Sampled {train['set_id'].nunique()} train + {test['set_id'].nunique()} held-out "
          f"outfits, {len(train) + len(test)} items")
    return pd.concat([train, test], ignore_index=True)


def _summary(items, label):
    print(f"{label}: {len(items)} eligible items (tops, bottoms, outerwear, shoes) in "
          f"{items['set_id'].nunique()} outfits; menswear-friendly outfits: "
          f"{items.loc[items['menswear'], 'set_id'].nunique()}")


def pick_dataset(cfg, seed) -> pd.DataFrame:
    """Use whichever Polyvore release is attached on Kaggle.

    1. Polyvore Outfits (polyvore_item_metadata.json + images/<item_id>.jpg).
    2. Maryland Polyvore (images/<set_id>/<index>.jpg or <set_id>_<index>.jpg); outfit
       metadata is read from the input or downloaded from GitHub.
    """
    data_dir = cfg["data_dir"]
    show_inputs(data_dir)
    om = find_outfits_metadata(data_dir, cfg.get("outfits_version", "nondisjoint"))
    if om is not None:
        items = load_outfits_items(om, cfg.get("outfits_version", "nondisjoint"))
        _summary(items, f"Polyvore Outfits metadata at {om}")
        sample = _split_sample(items, cfg, seed)
        found = find_flat_image_dir(data_dir, list(sample["image_key"][:400]))
        if found:
            root, ext = found
            print(f"Images: {root} (<item_id>.{ext})")
            return sample.assign(image_path=[str(root / f"{k}.{ext}") for k in sample["image_key"]])
        print("Polyvore Outfits metadata found but no matching images; trying Maryland Polyvore")

    meta_dir = Path(cfg["meta_dir"]) if cfg.get("meta_dir") else find_metadata(data_dir)
    if meta_dir is None:
        meta_dir = download_metadata(Path(tempfile.gettempdir()) / "polyvore_meta")
    items = load_items(meta_dir)
    _summary(items, f"Maryland Polyvore metadata at {meta_dir}")
    sample = _split_sample(items, cfg, seed)
    found = find_image_root(data_dir, list(sample["set_id"].drop_duplicates()[:200]))
    if found:
        root, ext = found
        print(f"Images: {root} (<set_id>/<index>.{ext})")
        return sample.assign(image_path=[str(root / s / f"{i}.{ext}")
                                         for s, i in zip(sample["set_id"], sample["index"])])
    found = find_flat_image_dir(data_dir, list(sample["item_id"][:400]))
    if found:
        root, ext = found
        print(f"Images: {root} (<set_id>_<index>.{ext})")
        return sample.assign(image_path=[str(root / f"{k}.{ext}") for k in sample["item_id"]])
    raise SystemExit(
        f"Could not find Polyvore images under {data_dir}. On Kaggle, Add Input a Polyvore "
        "dataset that contains images (see notebooks/04-exp004-outfit-kaggle.ipynb).")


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

    heads = None
    if cfg.get("heads") and Path(cfg["heads"]).exists():
        heads = json.loads(Path(cfg["heads"]).read_text())
        print(f"Attribute heads: {cfg['heads']}")
    else:
        print("No attribute heads found; running image/text variants only")

    cached = find_cached(Path(args.reuse_dir)) if args.reuse_dir else None
    if cached:
        prev = relabel_menswear(pd.read_csv(cached[2], dtype={"set_id": str}))
        print(f"Reusing {len(prev)} embeddings from {cached[0].parent}")
        img = np.load(cached[0])
        if len(img) != len(prev):
            raise SystemExit(f"{cached[0]} has {len(img)} rows but items.csv has {len(prev)}; "
                             "delete that folder and run again")
        text = np.load(cached[1]) if cached[1] else None
        tables = run(prev, out, cfg["model"], encoder_factory=load_encoder, heads=heads,
                     device=cfg.get("device", "auto"), seed=seed, cached=(img, text))
    else:
        sample = pick_dataset(cfg, seed)
        tables = run(sample, out, cfg["model"], encoder_factory=load_encoder, heads=heads,
                     device=cfg.get("device", "auto"), batch_size=int(cfg.get("batch_size", 32)),
                     seed=seed)
    print(tables.to_string(index=False))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
