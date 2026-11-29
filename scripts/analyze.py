"""Final tables: accuracy and efficiency of every evaluated run, with bootstrap CIs over recordings.

``python scripts/analyze.py`` reads ``results/eval_<run>_<split>_frames.csv.gz`` (from evaluate.py) and
``results/efficiency_<run>.json`` and writes ``results/summary_<split>.csv``, ``results/paired_<split>.csv``
(ANN minus SNN per recording, with bootstrap CI) and ``results/per_subject_<split>.csv``.
The unit of resampling is the *recording* (the subjects are few, so intervals are wide).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SEED = 0


def boot_ci(vals: np.ndarray, n: int = 5000, seed: int = SEED) -> tuple[float, float]:
    """95% percentile bootstrap CI of the mean."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n, len(vals)))
    lo, hi = np.percentile(vals[idx].mean(1), [2.5, 97.5])
    return float(lo), float(hi)


def per_recording(run: str, split: str) -> pd.DataFrame | None:
    f = RES / f"eval_{run}_{split}_frames.csv.gz"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    g = d.groupby("recording")
    out = pd.DataFrame(
        {
            "mean_px_all": g["err_px"].mean(),
            "p10_all": g["err_px"].apply(lambda e: float((e < 10).mean())),
            "n": g.size(),
        }
    )
    return out


def main() -> None:
    runs = sorted(
        {p.name.split("_frames")[0][5:].rsplit("_", 1)[0] for p in RES.glob("eval_*_frames.csv.gz")}
    )
    for split in ("val", "heldout"):
        rows, per = [], {}
        for run in runs:
            pr = per_recording(run, split)
            if pr is None:
                continue
            per[run] = pr
            m = pr["mean_px_all"].to_numpy()
            lo, hi = boot_ci(m)
            # frame-pooled values (what the official metric would report)
            f = pd.read_csv(RES / f"eval_{run}_{split}_frames.csv.gz")
            row = {
                "run": run,
                "pooled_mean_px_all": float(f["err_px"].mean()),
                "pooled_mean_px_open": float(f.loc[f["closed"] < 0.5, "err_px"].mean()),
                "pooled_p10_all": float((f["err_px"] < 10).mean()),
                "recording_mean_px": float(m.mean()),
                "recording_ci_lo": lo,
                "recording_ci_hi": hi,
            }
            e = RES / f"efficiency_{run}.json"
            if e.exists():
                j = json.loads(e.read_text())
                row.update(
                    params=j["params"],
                    ops_per_pred=j.get("total_macs", j.get("total_sops")),
                    energy_uj_est=j["energy_uj_estimate"],
                    cpu_latency_ms=j["latency_ms_median"],
                    mean_spike_rate=j.get("mean_rate", np.nan),
                )
            rows.append(row)
        if not rows:
            continue
        # seed-averaged groups: same recordings, mean over the three training seeds
        groups = {
            "ANN CNN-GRU (mean of 3 seeds)": ["ann_baseline", "ann_baseline_s1", "ann_baseline_s2"],
            "SNN base (mean of 3 seeds)": ["snn_base", "snn_base_s1", "snn_base_s2"],
        }
        for gname, members in groups.items():
            if all(m in per for m in members):
                avg = sum(per[m]["mean_px_all"] for m in members) / len(members)
                per[gname] = pd.DataFrame({"mean_px_all": avg})
                lo, hi = boot_ci(avg.to_numpy())
                seed_means = [float(per[m]["mean_px_all"].mean()) for m in members]
                rows.append(
                    {
                        "run": gname,
                        "recording_mean_px": float(avg.mean()),
                        "recording_ci_lo": lo,
                        "recording_ci_hi": hi,
                        "seed_sd_of_recording_mean": float(np.std(seed_means, ddof=1)),
                    }
                )
        pd.DataFrame(rows).to_csv(RES / f"summary_{split}.csv", index=False)
        pair_rows = []
        ann = [r for r in per if "ANN" in r or r.startswith("ann")]
        snn = [r for r in per if "SNN" in r or r.startswith("snn")]
        for a in ann:
            for s in snn:
                d = (per[a]["mean_px_all"] - per[s]["mean_px_all"]).to_numpy()
                lo, hi = boot_ci(d)
                pair_rows.append(
                    {
                        "ann": a,
                        "snn": s,
                        "mean_diff_px_(ann-snn)": d.mean(),
                        "ci_lo": lo,
                        "ci_hi": hi,
                        "n_recordings": len(d),
                        "n_ann_better": int((d < 0).sum()),
                    }
                )
        pd.DataFrame(pair_rows).to_csv(RES / f"paired_{split}.csv", index=False)
        sub = pd.concat({r: p["mean_px_all"] for r, p in per.items()}, axis=1)
        sub["subject"] = [int(i.split("_")[0]) for i in sub.index]
        sub.groupby("subject").mean().to_csv(RES / f"per_subject_{split}.csv")
        print(split)
        print(pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    main()
