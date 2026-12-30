"""Regenerate cpp/tests/data: a tiny random network, random events, and what PyTorch predicts for them.

python cpp/tools/make_test_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from compare_with_pytorch import run_pytorch
from export_events import RECORD, STEP_US, write_evt
from export_model import collect_tensors, write_snnw

from snn_eye_tracker.models import SpikingTracker

OUT = Path(__file__).resolve().parents[1] / "tests" / "data"
STEPS = 60


def main() -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = SpikingTracker(n_bins=5, width_mult=0.25).eval()
    with torch.no_grad():
        # Random weights are too small to make neurons spike, so they are scaled up.
        for layer, scale in ((model.conv1, 8), (model.conv2, 5), (model.conv3, 4), (model.fc1, 4)):
            layer.weight *= scale
        for i, beta in enumerate((0.8, 0.85, 0.9, 0.95), start=1):
            getattr(model, f"lif{i}").beta.fill_(beta)

    n = 200 * STEPS
    t = np.sort(rng.integers(0, STEPS * STEP_US, n))
    t[-1] = STEPS * STEP_US - 1  # the recording ends exactly at the last step
    x, y, p = rng.integers(0, 80, n), rng.integers(0, 60, n), rng.integers(0, 2, n)

    OUT.mkdir(parents=True, exist_ok=True)
    write_snnw(OUT / "small.snnw", collect_tensors(model.state_dict(), model.n_bins))
    write_evt(OUT / "small.evt", t, x, y, p)

    model.collect_stats = True
    predictions, _ = run_pytorch(model, np.frombuffer((OUT / "small.evt").read_bytes()[4:], RECORD))
    for name in ("lif1", "lif2", "lif3", "lif4"):
        rate = model.stats[f"spikes_{name}"] / model.stats[f"neuron_steps_{name}"]
        print(f"{name}: {100 * rate:.1f} % of the neurons spike per time bin")
        if rate == 0:
            raise SystemExit(f"{name} never spikes, so the test would prove nothing")
    with open(OUT / "small_expected.csv", "w") as f:
        f.write("step,x,y\n")
        for i, (px, py) in enumerate(predictions):
            f.write(f"{i},{px:.6f},{py:.6f}\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
