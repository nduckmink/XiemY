"""Run EXP-010: occasion learned from Polyvore outfit titles, checked on FashionStylist.

Example (Colab):
    python scripts/fetch_polyvore_kaggle.py --out /content/titles --titles-only
    python scripts/run_exp010_occasion_data.py --exp004-dir /content/drive/MyDrive/XiemY/exp004 \\
        --fpi-dir /content/fpi --titles /content/titles --out /content/drive/MyDrive/XiemY/exp010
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

from xiemy.experiments.exp010 import fetch_fashionstylist, run
from xiemy.models.encoders import load_encoder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp004-dir", required=True)
    ap.add_argument("--fpi-dir", required=True)
    ap.add_argument("--titles", required=True, help="polyvore_outfit_titles.json or its folder")
    ap.add_argument("--fs-dir", default="data/raw/fashionstylist")
    ap.add_argument("--heads", default=HEADS)
    ap.add_argument("--exclude", default=HEAD_TRAINING)
    ap.add_argument("--avoid", default=EXP006_ITEMS)
    ap.add_argument("--out", default="outputs/exp010")
    ap.add_argument("--wardrobes", type=int, default=20)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    fs = None
    try:
        fs = fetch_fashionstylist(Path(args.fs_dir))
    except OSError as e:
        print(f"FashionStylist not downloaded ({e}); skipping the independent check")
    heads = json.loads(Path(args.heads).read_text())
    res = run(args.exp004_dir, args.fpi_dir, heads, args.out,
              encoder_factory=lambda k, d: load_encoder(k, d), titles_path=args.titles,
              fs_root=fs, device=args.device, exclude_ids=head_training_ids(args.exclude),
              avoid_ids=exp006_wardrobe_ids(args.avoid), n_wardrobes=args.wardrobes,
              seed=args.seed)
    for name in ("by_occasion", "polyvore_auc", "fashionstylist"):
        print(f"\n{name}\n{res[name].to_string()}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
