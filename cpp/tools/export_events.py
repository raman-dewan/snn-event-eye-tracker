"""Convert a cached recording to an .evt file for the C++ engine.

python cpp/tools/export_events.py --recording cache/3et_plus/train/8_4 --out 8_4.evt

The cache folder holds t.npy (microseconds), pix.npy (y * 80 + x) and p.npy (polarity).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

STEP_US = 10_000
RECORD = np.dtype([("t", "<u4"), ("x", "u1"), ("y", "u1"), ("p", "u1"), ("unused", "u1")])


def write_evt(path: Path, t: np.ndarray, x: np.ndarray, y: np.ndarray, p: np.ndarray) -> None:
    """Write events sorted by time, with ``t`` in microseconds from the start of the recording."""
    records = np.zeros(len(t), RECORD)
    records["t"], records["x"], records["y"], records["p"] = t, x, y, p
    path.write_bytes(b"EVT1" + records.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--recording", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seconds", type=float, default=0, help="keep only the start (0 = all)")
    args = ap.parse_args()
    t = np.load(args.recording / "t.npy", mmap_mode="r")
    end = np.searchsorted(t, args.seconds * 1e6) if args.seconds else len(t)
    pix = np.asarray(np.load(args.recording / "pix.npy", mmap_mode="r")[:end])
    p = np.asarray(np.load(args.recording / "p.npy", mmap_mode="r")[:end])
    write_evt(args.out, np.asarray(t[:end]), pix % 80, pix // 80, p)
    print(f"wrote {args.out} ({end} events, {int(t[end - 1]) // STEP_US + 1} steps)")


if __name__ == "__main__":
    main()
