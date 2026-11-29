"""Write a small synthetic dataset in the 3ET+ layout (for tests and pipeline checks only)."""

from __future__ import annotations

import argparse

from snn_eye_tracker.synthetic import make_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--subjects", type=int, default=8)
    ap.add_argument("--sessions", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=30.0)
    args = ap.parse_args()
    names = make_dataset(args.out, args.subjects, args.sessions, args.seconds)
    print(f"wrote {len(names)} recordings to {args.out}")


if __name__ == "__main__":
    main()
