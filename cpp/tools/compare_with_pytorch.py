"""Check the C++ engine against the original PyTorch model, step by step, and time PyTorch.

./cpp/build/snn_track model.snnw recording.evt > predictions.csv
python cpp/tools/compare_with_pytorch.py --checkpoint model.pt --events recording.evt \\
    --predictions predictions.csv
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from export_events import RECORD, STEP_US

from snn_eye_tracker.events import count_tensor
from snn_eye_tracker.models import SpikingTracker

SCALE = np.array([80.0, 60.0])


@torch.no_grad()
def run_pytorch(model: SpikingTracker, events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predictions in pixels and milliseconds per step, streaming with one CPU thread."""
    torch.set_num_threads(1)
    n_steps = int(events["t"][-1]) // STEP_US + 1
    first = np.searchsorted(events["t"], np.arange(n_steps + 1, dtype=np.int64) * STEP_US)
    state, predictions, times = None, [], []
    for i in range(n_steps):
        ev = events[first[i] : first[i + 1]]
        x = count_tensor(ev["t"], ev["x"], ev["y"], ev["p"], i, 1, model.n_bins, 80, 60)
        tensor = torch.from_numpy(x)
        start = time.perf_counter()  # building the input tensor is not counted
        out, state = model.step(tensor, state)
        times.append((time.perf_counter() - start) * 1e3)
        predictions.append(out[0].numpy() * SCALE)
    return np.array(predictions), np.array(times)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    args = ap.parse_args()

    blob = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = blob["cfg"]["model"]
    model = SpikingTracker(cfg.get("n_bins", 5), cfg.get("width_mult", 1.0))
    model.load_state_dict(blob["model"])
    model.eval()
    events = np.frombuffer(args.events.read_bytes()[4:], RECORD)
    reference, times = run_pytorch(model, events)

    ours = np.loadtxt(args.predictions, delimiter=",", skiprows=1, ndmin=2)[:, 1:]
    if ours.shape != reference.shape:
        raise SystemExit(f"different number of steps: {len(ours)} vs {len(reference)}")
    gap = np.abs(ours - reference).max(axis=1)
    print(f"steps compared            {len(gap)}")
    print(f"largest difference        {gap.max():.6f} px")
    print(f"95th percentile           {np.percentile(gap, 95):.6f} px")
    print(f"PyTorch, median           {np.median(times):.3f} ms per step (1 thread)")
    print(f"PyTorch, 95th percentile  {np.percentile(times, 95):.3f} ms")


if __name__ == "__main__":
    main()
