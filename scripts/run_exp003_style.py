"""Run EXP-003 (Style model: embedding quality + preference learning).

Example (Kaggle):
    python scripts/run_exp003_style.py --config configs/exp-003-style-model.yaml \
        --data-dir /kaggle/input --out /kaggle/working/exp003

To skip the slow image step, point --reuse-dir at a folder holding emb_fashion-clip.npy and
sample_fashion-clip.csv from an earlier EXP-002 or EXP-003 run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from xiemy.data.fashion_product_images import load_menswear, sample_balanced
from xiemy.experiments.exp003 import run
from xiemy.models.encoders import load_encoder


def find_cached(root: Path, model: str) -> tuple[Path, Path] | None:
    for emb in sorted(root.rglob(f"emb_{model}.npy")):
        sample = emb.with_name(f"sample_{model}.csv")
        if sample.exists():
            return emb, sample
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp-003-style-model.yaml")
    ap.add_argument("--data-dir", help="Folder containing styles.csv (searched recursively)")
    ap.add_argument("--out", help="Output folder")
    ap.add_argument("--n", type=int, help="Number of images to sample")
    ap.add_argument("--device", help="auto, cpu or cuda")
    ap.add_argument("--reuse-dir", help="Folder with embeddings from an earlier run (optional)")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("data_dir", "out", "n", "device"):
        val = getattr(args, key)
        if val is not None:
            cfg[key] = val
    model, seed = cfg["model"], int(cfg.get("seed", 42))

    df = load_menswear(cfg["data_dir"])
    print(f"Men's items mapped to taxonomy v0: {len(df)}")
    emb = None
    cached = find_cached(Path(args.reuse_dir), model) if args.reuse_dir else None
    if cached:
        emb = np.load(cached[0])
        ids = pd.read_csv(cached[1])["id"]
        keep = ids.isin(df["id"]).values  # items still in the current taxonomy
        emb = emb[keep]
        sample = df.set_index("id").loc[ids[keep]].reset_index()  # current labels, earlier order
        print(f"Reusing {len(emb)} embeddings from {cached[0]}")
    else:
        if args.reuse_dir:
            print(f"No emb_{model}.npy + sample_{model}.csv under {args.reuse_dir}; embedding images")
        sample = sample_balanced(df, int(cfg["n"]), seed=seed)
    print(f"Items: {len(sample)}")

    tables = run(
        sample,
        model,
        cfg["out"],
        encoder_factory=load_encoder,
        device=cfg.get("device", "auto"),
        batch_size=int(cfg.get("batch_size", 32)),
        test_frac=float(cfg.get("test_frac", 0.3)),
        n_random_users=int(cfg.get("n_random_users", 40)),
        reps=int(cfg.get("reps", 5)),
        seed=seed,
        emb=emb,
    )
    for name, t in tables.items():
        print(f"\n{name}\n{t.to_string(index=False)}")
    print(f"Saved to {cfg['out']}")


if __name__ == "__main__":
    main()
