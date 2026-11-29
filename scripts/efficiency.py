"""Efficiency report for a checkpoint: ``python scripts/efficiency.py --checkpoint runs/snn_base.pt``.

Writes ``results/efficiency_<run>.json``. See ``snn_eye_tracker/efficiency.py`` for the counting
conventions and the (clearly labelled) energy estimate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from snn_eye_tracker.config import representation
from snn_eye_tracker.data import load_split
from snn_eye_tracker.efficiency import (
    ann_macs_per_step,
    count_params,
    cpu_latency_ms,
    energy_estimate_uj,
    snn_stats,
)
from snn_eye_tracker.models import CNNGRU, SpikingTracker
from snn_eye_tracker.training import load_checkpoint, make_splits

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="heldout", choices=["val", "heldout"])
    args = ap.parse_args()
    model, cfg = load_checkpoint(Path(args.checkpoint), torch.device("cpu"))
    rep, n_bins = representation(cfg["model"])
    res: dict = {"run": cfg["name"], "params": count_params(model), "n_bins": n_bins}
    if isinstance(model, CNNGRU):
        macs = ann_macs_per_step(model)
        res.update(macs)
        res["energy_uj_estimate"] = energy_estimate_uj(macs=macs["total_macs"])
    elif isinstance(model, SpikingTracker):
        splits, _ = make_splits(cfg)
        recs = load_split(Path(cfg["data_dir"]), Path(cfg["cache_dir"]), splits[args.split])
        st = snn_stats(model, recs, n_bins, torch.device("cpu"))
        res.update(st)
        res["energy_uj_estimate"] = energy_estimate_uj(
            sops=st["total_sops"], neuron_updates=st["neuron_updates"]
        )
    res.update(cpu_latency_ms(model, rep, n_bins))
    (ROOT / "results" / f"efficiency_{cfg['name']}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
