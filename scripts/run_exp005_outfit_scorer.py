"""Run EXP-005 (Outfit engine v0 on sample wardrobes) from an EXP-004 output folder.

Example:
    python scripts/run_exp005_outfit_scorer.py --exp004-dir path/to/exp004 --out outputs/exp005

The folder needs emb_image.npy, items.csv (and optionally emb_text.npy) from an EXP-004 run.
CPU only, a few minutes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from xiemy.experiments.exp005 import run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp004-dir", required=True)
    ap.add_argument("--heads", default="docs/experiments/results/exp002/heads_fashion-clip.json")
    ap.add_argument("--out", default="outputs/exp005")
    ap.add_argument("--wardrobes", type=int, default=100)
    ap.add_argument("--outfits-per-wardrobe", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    heads = json.loads(Path(args.heads).read_text())
    tables = run(args.exp004_dir, heads, args.out, args.wardrobes, args.outfits_per_wardrobe,
                 seed=args.seed)
    for name, t in tables.items():
        print(f"\n{name}\n{t.to_string()}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
