"""Write a Kaggle ``submission.csv`` (row_id, x, y in 80x60 pixels) for the 11 test recordings.

Uses only the *events* of the test split (its label files are never read). Row order follows the
official ``test_files.txt`` order, which reproduces the 8740 rows of ``sample_submission.csv``.
Uploading to Kaggle is a separate manual step: ``kaggle competitions submit -c
event-based-eye-tracking-cvpr-2025 -f submission.csv -m "<message>"`` (check the competition's
late-submission rules first).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from snn_eye_tracker.config import representation
from snn_eye_tracker.data import load_split
from snn_eye_tracker.evaluation import predict_frames
from snn_eye_tracker.training import load_checkpoint, resolve_device

TEST_ORDER = ["1_1", "2_2", "3_1", "4_2", "5_2", "6_4", "7_5", "8_2", "8_3", "10_2", "12_4"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="submission.csv")
    args = ap.parse_args()
    device = resolve_device("auto")
    model, cfg = load_checkpoint(Path(args.checkpoint), device)
    rep, n_bins = representation(cfg["model"])
    recs = load_split(Path(cfg["data_dir"]), Path(cfg["cache_dir"]), TEST_ORDER, "test")
    df = predict_frames(model, recs, rep, n_bins, device, cfg["train"]["seq_len"])
    # keep the official recording order, then frames in time order
    df["rec_order"] = df["recording"].map({n: i for i, n in enumerate(TEST_ORDER)})
    df = df.sort_values(["rec_order", "step"]).reset_index(drop=True)
    sub = pd.DataFrame({"row_id": range(len(df)), "x": df["pred_x"], "y": df["pred_y"]})
    sub["x"] = sub["x"].clip(0, 80)
    sub["y"] = sub["y"].clip(0, 60)
    sub.to_csv(args.out, index=False)
    print(f"{args.out}: {len(sub)} rows (expected 8740)", "OK" if len(sub) == 8740 else "MISMATCH")


if __name__ == "__main__":
    main()
