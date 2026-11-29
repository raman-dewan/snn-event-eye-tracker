"""Train a model: ``python scripts/train.py --config configs/ann_baseline.yaml [--set train.lr=0.002 ...]``."""

from __future__ import annotations

import argparse

from snn_eye_tracker.config import load_config
from snn_eye_tracker.training import run_training


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides such as train.epochs=5")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    ckpt = run_training(cfg)
    print(f"checkpoint: {ckpt}")


if __name__ == "__main__":
    main()
