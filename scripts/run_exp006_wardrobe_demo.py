"""Run EXP-006: Outfit engine v0 on sample men's wardrobes from Fashion Product Images.

Example (Colab, GPU optional):
    python scripts/run_exp006_wardrobe_demo.py --exp004-dir /content/drive/MyDrive/XiemY/exp004 \\
        --fpi-dir /content/fpi --out /content/drive/MyDrive/XiemY/exp006

--exp004-dir needs emb_image.npy + items.csv from the EXP-004 run (compatibility model).
--fpi-dir is any folder holding styles.csv and images/ (the small Kaggle copy is enough).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from xiemy.experiments.exp006 import run
from xiemy.models.encoders import load_encoder

HEADS = "docs/experiments/results/exp002/heads_fashion-clip.json"
HEAD_TRAINING = "docs/experiments/results/exp002/sample_fashion-clip.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp004-dir", required=True)
    ap.add_argument("--fpi-dir", required=True)
    ap.add_argument("--heads", default=HEADS)
    ap.add_argument("--exclude", default=HEAD_TRAINING,
                    help="CSV whose id column lists items the attribute heads were trained on")
    ap.add_argument("--out", default="outputs/exp006")
    ap.add_argument("--wardrobes", type=int, default=20)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    heads = json.loads(Path(args.heads).read_text())
    exclude = pd.read_csv(args.exclude)["id"].astype(str) if Path(args.exclude).exists() else []
    res = run(args.exp004_dir, args.fpi_dir, heads, args.out,
              encoder_factory=lambda k, d: load_encoder(k, d), device=args.device,
              exclude_ids=list(exclude), n_wardrobes=args.wardrobes, seed=args.seed)
    for name in ("attributes", "by_scenario", "taste"):
        print(f"\n{name}\n{res[name].to_string()}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
