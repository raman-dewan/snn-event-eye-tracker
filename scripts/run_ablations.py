"""Ablations of the spiking tracker: bin width, number of time steps (sequence context) and width.

``python scripts/run_ablations.py --base configs/snn_base.yaml [--epochs N]`` trains each variant and
writes ``results/ablations.csv`` using *validation* participants only (the held-out split is never
used for choices). Each run is also logged under results/runs/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from snn_eye_tracker.config import load_config
from snn_eye_tracker.training import run_training

ROOT = Path(__file__).resolve().parents[1]
# bins per 10 ms label step -> bin width 10/n ms; sequence length in label steps; channel multiplier
GRID = {
    "n_bins": [1, 2, 5, 10],
    "seq_len": [10, 30, 60],
    "width_mult": [0.5, 1.0, 2.0],
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="configs/snn_base.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--only", nargs="*", default=None, help="subset of ablation names")
    args = ap.parse_args()
    rows = []
    csv = ROOT / "results" / "ablations.csv"
    for abl, values in GRID.items():
        if args.only and abl not in args.only:
            continue
        for v in values:
            ov = [f"name=abl_{abl}_{v}"]
            ov.append(f"train.seq_len={v}" if abl == "seq_len" else f"model.{abl}={v}")
            if args.epochs:
                ov.append(f"train.epochs={args.epochs}")
            cfg = load_config(args.base, ov)
            run_training(cfg)
            m = pd.read_csv(ROOT / "results" / "runs" / cfg["name"] / "metrics.csv")
            best = m.loc[m["val_mean_px_all"].idxmin()]
            rows.append(
                {
                    "ablation": abl,
                    "value": v,
                    "run": cfg["name"],
                    "val_mean_px_all": best["val_mean_px_all"],
                    "val_p10_all": best["val_p10_all"],
                    "epoch": int(best["epoch"]),
                }
            )
            pd.DataFrame(rows).to_csv(csv, index=False)
    print(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
