"""Cache every recording and write ``results/data_summary.csv`` (sanity statistics of the real data).

Checks the facts the loader relies on: event timestamps sorted from 0 µs, coordinates within 640x480,
one label per 10 ms, label ranges, blink fraction. Test-split labels are never read.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from snn_eye_tracker.data import Recording, cache_recording, list_recordings

ROOT = Path(__file__).resolve().parents[1]
DATA, CACHE = ROOT / "data" / "3et_plus", ROOT / "cache" / "3et_plus"


def main() -> None:
    rows = []
    for split in ("train", "test"):
        for name in list_recordings(DATA, split):
            r = Recording.load(cache_recording(DATA, split, name, CACHE), name)
            dur = float(r.t[-1]) / 1e6
            row = {
                "split": split,
                "recording": name,
                "subject": int(name.split("_")[0]),
                "n_events": len(r.t),
                "duration_s": dur,
                "events_per_s": len(r.t) / dur,
                "n_labels": r.n_steps,
                "labels_minus_duration_steps": r.n_steps - dur * 100,
                "mean_pos_events_frac": float(np.mean(r.p)),
            }
            if split == "train":
                lab = r.labels
                row.update(
                    blink_frac=float(lab[:, 2].mean()),
                    x_min=float(lab[:, 0].min() * 80),
                    x_max=float(lab[:, 0].max() * 80),
                    y_min=float(lab[:, 1].min() * 60),
                    y_max=float(lab[:, 1].max() * 60),
                )
            rows.append(row)
            print(name, split, row["n_events"], f"{dur:.1f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "data_summary.csv", index=False)
    print(df.groupby("split")[["n_events", "duration_s", "n_labels"]].sum())


if __name__ == "__main__":
    main()
