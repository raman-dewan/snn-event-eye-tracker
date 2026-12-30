"""Measure the time per 10 ms step for quiet to very busy input and write results/speed.csv.

python cpp/tools/measure_speed.py

The first row imitates real recordings: 5500 events per step, and firing thresholds chosen so that
the three convolution layers spike as often as they do on real 3ET+ data (7.5, 4.4 and 9.7 % of
the neurons per time bin, reported in results/efficiency_snn_base.json).
The other rows use the demo model as it is. All events are random: this measures speed, and says
nothing about accuracy.
"""

from __future__ import annotations

import argparse
import re
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from export_events import STEP_US, write_evt

STEPS = 500
ROOT = Path(__file__).resolve().parents[1]
REAL_EVENTS = 5500
REAL_THRESHOLDS = {"lif1": 4.2, "lif2": 9.5, "lif3": 0.94, "lif4": 0.01}
RATES = (10, 100, 350, 1000, 2500, 5000, 10000, 20000)
FIELDS = {
    "events_per_step": r"events per step\s+([\d.]+)",
    "spike_rate_percent": r"spike rate\s+([\d.]+)",
    "million_additions_per_step": r"additions per step\s+([\d.]+)",
    "event_driven_ms": r"event-driven, median\s+([\d.]+)",
    "dense_ms": r"dense, median\s+([\d.]+)",
    "speed_up": r"speed-up\s+([\d.]+)",
}


def set_thresholds(model: bytes, thresholds: dict[str, float]) -> bytes:
    """Copy of a .snnw file with other firing thresholds."""
    for layer, value in thresholds.items():
        name = f"{layer}.threshold".encode()
        at = model.index(name) + len(name) + 8  # skip the number of dimensions (1) and the size (1)
        model = model[:at] + struct.pack("<f", value) + model[at + 4 :]
    return model


def random_events(path: Path, per_step: int, rng: np.random.Generator) -> None:
    n = per_step * STEPS
    t = np.sort(rng.integers(0, STEPS * STEP_US, n))
    t[-1] = STEPS * STEP_US - 1
    write_evt(path, t, rng.integers(0, 80, n), rng.integers(0, 60, n), rng.integers(0, 2, n))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "demo_synthetic.snnw")
    ap.add_argument("--bench", type=Path, default=ROOT / "build" / "snn_bench")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "speed.csv")
    ap.add_argument("--keep", type=Path, help="also save the first row's model and events here")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    lines = [",".join(["input", *FIELDS])]
    print(lines[0])
    with tempfile.TemporaryDirectory() as tmp:
        folder = args.keep or Path(tmp)
        folder.mkdir(parents=True, exist_ok=True)
        real_model, real_events = folder / "like_real.snnw", folder / "like_real.evt"
        real_model.write_bytes(set_thresholds(args.model.read_bytes(), REAL_THRESHOLDS))
        random_events(real_events, REAL_EVENTS, rng)
        jobs = [("like real recordings", real_model, real_events)]
        for rate in RATES:
            events = Path(tmp) / f"{rate}.evt"
            random_events(events, rate, rng)
            jobs.append((f"{rate} random events", args.model, events))
        for label, model, events in jobs:
            out = subprocess.run(
                [args.bench, model, events, "5"], capture_output=True, text=True, check=True
            ).stdout
            values = [re.search(pattern, out).group(1) for pattern in FIELDS.values()]
            lines.append(",".join([label, *values]))
            print(lines[-1], flush=True)
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
