"""Run EXP-008: occasion scored by a model (zero-shot or learned from Polyvore outfit titles).

Example (Colab):
    python scripts/run_exp008_occasion_model.py --exp004-dir /content/drive/MyDrive/XiemY/exp004 \\
        --fpi-dir /content/fpi --out /content/drive/MyDrive/XiemY/exp008

Same new wardrobes and tuning set as EXP-007 (the EXP-007 rule table is run as the baseline).
--titles: folder or file with polyvore_outfit_titles.json; without it, zero-shot only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from xiemy.experiments.exp008 import run
from xiemy.models.encoders import load_encoder

HEADS = "docs/experiments/results/exp002/heads_fashion-clip.json"
HEAD_TRAINING = "docs/experiments/results/exp002/sample_fashion-clip.csv"
EXP006_ITEMS = "docs/experiments/results/exp006/catalog_items.csv"


def head_training_ids(path: str) -> list[str]:
    if not Path(path).exists():
        return []
    seen = pd.read_csv(path)
    if "is_test" in seen:  # EXP-002 test items were never trained on: keep them
        seen = seen[~seen["is_test"].astype(str).str.lower().isin({"true", "1"})]
    return list(seen["id"].astype(str))


def exp006_wardrobe_ids(path: str) -> list[str]:
    """Tops, bottoms and shoes of the EXP-006 wardrobes (left out so the wardrobes are new)."""
    if not Path(path).exists():
        return []
    df = pd.read_csv(path)
    # Outerwear is too scarce (41 men's items left in the small dataset) to skip: reuse it.
    return list(df.loc[(df["wardrobe"] >= 0) & (df["group"] != "outerwear"), "id"].astype(str))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp004-dir", required=True)
    ap.add_argument("--fpi-dir", required=True)
    ap.add_argument("--heads", default=HEADS)
    ap.add_argument("--exclude", default=HEAD_TRAINING)
    ap.add_argument("--avoid", default=EXP006_ITEMS, help="EXP-006 items; their wardrobes are skipped")
    ap.add_argument("--titles", default=None, help="polyvore_outfit_titles.json or its folder")
    ap.add_argument("--out", default="outputs/exp008")
    ap.add_argument("--wardrobes", type=int, default=20)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    heads = json.loads(Path(args.heads).read_text())
    res = run(args.exp004_dir, args.fpi_dir, heads, args.out,
              encoder_factory=lambda k, d: load_encoder(k, d), device=args.device,
              exclude_ids=head_training_ids(args.exclude), avoid_ids=exp006_wardrobe_ids(args.avoid),
              n_wardrobes=args.wardrobes, seed=args.seed, titles_path=args.titles)
    for name in ("by_occasion", "missing", "polyvore_auc"):
        print(f"\n{name}\n{res[name].to_string()}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
