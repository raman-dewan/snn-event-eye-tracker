"""Evaluate a checkpoint on a participant-level split (val or heldout).

``python scripts/evaluate.py --checkpoint runs/ann_baseline.pt --split heldout``
Writes ``results/eval_<run>_<split>.json`` (summary), ``..._frames.csv.gz`` (per frame) and
``..._breakdown.csv`` (error by proxy motion regime). Never use the held-out split for tuning.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from snn_eye_tracker.config import representation
from snn_eye_tracker.data import load_split
from snn_eye_tracker.evaluation import breakdown, predict_frames, summarize_frames
from snn_eye_tracker.training import load_checkpoint, make_splits, resolve_device

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="heldout", choices=["train", "val", "heldout"])
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = resolve_device(args.device)
    model, cfg = load_checkpoint(Path(args.checkpoint), device)
    rep, n_bins = representation(cfg["model"])
    splits, _ = make_splits(cfg)
    recs = load_split(Path(cfg["data_dir"]), Path(cfg["cache_dir"]), splits[args.split])
    df = predict_frames(model, recs, rep, n_bins, device, cfg["train"]["seq_len"])
    summary = {
        "run": cfg["name"],
        "split": args.split,
        "recordings": splits[args.split],
        **summarize_frames(df),
    }
    out = ROOT / "results"
    tag = f"eval_{cfg['name']}_{args.split}"
    (out / f"{tag}.json").write_text(json.dumps(summary, indent=2))
    df.to_csv(out / f"{tag}_frames.csv.gz", index=False, float_format="%.4f")
    breakdown(df).to_csv(out / f"{tag}_breakdown.csv")
    print(json.dumps(summary, indent=2))
    print(breakdown(df))


if __name__ == "__main__":
    main()
