"""Run EXP-001 (zero-shot attribute extraction).

Example (Kaggle):
    python scripts/run_exp001_zeroshot.py --config configs/exp-001-attr-zeroshot.yaml \
        --data-dir /kaggle/input --out /kaggle/working/exp001
"""

from __future__ import annotations

import argparse

import yaml

from xiemy.data.fashion_product_images import load_menswear, sample_balanced
from xiemy.experiments.exp001 import run
from xiemy.models.encoders import MODELS, load_encoder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp-001-attr-zeroshot.yaml")
    ap.add_argument("--data-dir", help="Folder containing styles.csv (searched recursively)")
    ap.add_argument("--out", help="Output folder")
    ap.add_argument("--n", type=int, help="Number of images to sample")
    ap.add_argument("--models", help="Comma-separated model keys: " + ",".join(MODELS))
    ap.add_argument("--device", help="auto, cpu or cuda")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("data_dir", "out", "n", "models", "device"):
        val = getattr(args, key)
        if val is not None:
            cfg[key] = val.split(",") if key == "models" else val

    df = load_menswear(cfg["data_dir"])
    print(f"Men's items mapped to taxonomy v0: {len(df)}")
    sample = sample_balanced(df, int(cfg["n"]), seed=int(cfg.get("seed", 42)))
    table = run(
        sample,
        list(cfg["models"]),
        cfg["out"],
        encoder_factory=load_encoder,
        device=cfg.get("device", "auto"),
        batch_size=int(cfg.get("batch_size", 32)),
        cpu_speed_images=int(cfg.get("cpu_speed_images", 64)),
    )
    print(table[["model", "attribute", "n", "macro_f1", "accuracy"]].to_string(index=False))
    print(f"Saved to {cfg['out']}")


if __name__ == "__main__":
    main()
