"""Run EXP-009: EXP-007 filter + model ranking, occasion learned from (simulated) swipes.

Example (Colab):
    python scripts/run_exp009_swipe_learning.py --exp004-dir /content/drive/MyDrive/XiemY/exp004 \\
        --fpi-dir /content/fpi --out /content/drive/MyDrive/XiemY/exp009

Same new wardrobes and tuning set as EXP-007 / EXP-008.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_exp008_occasion_model import (
    EXP006_ITEMS,
    HEAD_TRAINING,
    HEADS,
    exp006_wardrobe_ids,
    head_training_ids,
)

from xiemy.experiments.exp009 import run
from xiemy.models.encoders import load_encoder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp004-dir", required=True)
    ap.add_argument("--fpi-dir", required=True)
    ap.add_argument("--heads", default=HEADS)
    ap.add_argument("--exclude", default=HEAD_TRAINING)
    ap.add_argument("--avoid", default=EXP006_ITEMS)
    ap.add_argument("--out", default="outputs/exp009")
    ap.add_argument("--titles", default=None,
                    help="polyvore_outfit_titles.json or its folder: also try learned starts")
    ap.add_argument("--wardrobes", type=int, default=20)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    heads = json.loads(Path(args.heads).read_text())
    res = run(args.exp004_dir, args.fpi_dir, heads, args.out,
              encoder_factory=lambda k, d: load_encoder(k, d), device=args.device,
              exclude_ids=head_training_ids(args.exclude), avoid_ids=exp006_wardrobe_ids(args.avoid),
              n_wardrobes=args.wardrobes, seed=args.seed, titles_path=args.titles)
    for name in ("overall", "by_occasion"):
        print(f"\n{name}\n{res[name].to_string()}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
