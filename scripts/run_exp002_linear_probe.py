"""Run EXP-002 (linear probe vs zero-shot).

Example (Kaggle):
    python scripts/run_exp002_linear_probe.py --config configs/exp-002-linear-probe.yaml \
        --data-dir /kaggle/input --out /kaggle/working/exp002
"""

from __future__ import annotations

import argparse

import yaml

from xiemy.data.fashion_product_images import load_menswear, sample_balanced
from xiemy.experiments.exp002 import run
from xiemy.models.encoders import MODELS, load_encoder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp-002-linear-probe.yaml")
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
    print(f"Sampled {len(sample)} images")
    table = run(
        sample,
        list(cfg["models"]),
        cfg["out"],
        encoder_factory=load_encoder,
        device=cfg.get("device", "auto"),
        batch_size=int(cfg.get("batch_size", 32)),
        test_frac=float(cfg.get("test_frac", 0.2)),
        seed=int(cfg.get("seed", 42)),
    )
    if not table.empty:
        print(table[["model", "attribute", "method", "n_test", "macro_f1"]].to_string(index=False))
    print(f"Saved to {cfg['out']}")


if __name__ == "__main__":
    main()
