"""Make all figures from the files in results/: ``python scripts/make_figures.py [--out figures]``.

Only plots what exists (training curves, held-out comparison, motion-regime breakdown, efficiency,
ablations), so it can run at any stage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
COLORS = {"ann": "#1f77b4", "snn": "#d95f02"}


def kind(run: str) -> str:
    """'ann' for CNN-GRU runs, 'snn' otherwise (by run-name convention)."""
    return "ann" if "ann" in run else "snn"


def training_curves(out: Path, runs: list[str]) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for r in runs:
        f = RES / "runs" / r / "metrics.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        c = COLORS[kind(r)]
        ax[0].plot(df.epoch, df.train_loss, color=c, label=r)
        if "val_mean_px_all" in df:
            ax[1].plot(df.epoch, df.val_mean_px_all, color=c, label=r)
    ax[0].set(xlabel="epoch", ylabel="train loss (weighted MSE)", yscale="log")
    ax[1].set(xlabel="epoch", ylabel="validation mean error (px)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=150)
    plt.close(fig)


def comparison(out: Path, runs: list[str], split: str) -> None:
    rows = []
    for r in runs:
        f = RES / f"eval_{r}_{split}.json"
        if f.exists():
            rows.append(json.loads(f.read_text()))
    if not rows:
        return
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    names = [r["run"] for r in rows]
    cols = [COLORS[kind(n)] for n in names]
    ax[0].bar(names, [r["mean_px_all"] for r in rows], color=cols)
    ax[0].set(ylabel=f"mean error, all frames (px), {split}")
    ax[1].bar(names, [r["p10_all"] for r in rows], color=cols)
    ax[1].set(ylabel=f"p10 accuracy, {split}", ylim=(0, 1))
    for a in ax:
        a.tick_params(axis="x", rotation=45)
        for lab in a.get_xticklabels():
            lab.set_ha("right")
    fig.tight_layout()
    fig.savefig(out / f"comparison_{split}.png", dpi=150)
    plt.close(fig)


def breakdown(out: Path, runs: list[str], split: str) -> None:
    frames = {}
    for r in runs:
        f = RES / f"eval_{r}_{split}_breakdown.csv"
        if f.exists():
            frames[r] = pd.read_csv(f, index_col=0)["mean"]
    if not frames:
        return
    df = pd.DataFrame(frames)
    ax = df.plot.bar(figsize=(8, 3.4), color=[COLORS[kind(c)] for c in df.columns])
    ax.legend(fontsize=6, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.set(ylabel=f"mean error (px), {split}", xlabel="proxy motion regime (from label speed)")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(out / f"breakdown_{split}.png", dpi=150)
    plt.close()


def efficiency(out: Path, runs: list[str]) -> None:
    rows = []
    for r in runs:
        f = RES / f"efficiency_{r}.json"
        if f.exists():
            rows.append(json.loads(f.read_text()))
    if not rows:
        return
    names = [r["run"] for r in rows]
    cols = [COLORS[kind(n)] for n in names]
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
    ax[0].bar(names, [r["params"] / 1e6 for r in rows], color=cols)
    ax[0].set(ylabel="parameters (M)")
    ops = [r.get("total_macs", r.get("total_sops", 0)) / 1e6 for r in rows]
    ax[1].bar(names, ops, color=cols)
    ax[1].set(ylabel="MACs (ANN) / SOPs (SNN)\nper prediction (millions)", yscale="log")
    ax[2].bar(names, [r["energy_uj_estimate"] for r in rows], color=cols)
    ax[2].set(ylabel="energy estimate (uJ/prediction)\nHorowitz 2014, ops only", yscale="log")
    ax[3].bar(names, [r["latency_ms_median"] for r in rows], color=cols)
    ax[3].set(ylabel="CPU latency per step\n(ms, 1 thread)")
    for a in ax:
        a.tick_params(axis="x", rotation=45)
        for lab in a.get_xticklabels():
            lab.set_ha("right")
    fig.tight_layout()
    fig.savefig(out / "efficiency.png", dpi=150)
    plt.close(fig)


def ablations(out: Path) -> None:
    f = RES / "ablations.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    seeds = []
    for r in ("snn_base", "snn_base_s1", "snn_base_s2"):
        sf = RES / "runs" / r / "summary.json"
        if sf.exists():
            seeds.append(json.loads(sf.read_text())["best_val_mean_px_all"])
    fig, ax = plt.subplots(
        1, len(df.groupby("ablation")), figsize=(4 * df["ablation"].nunique(), 3.2)
    )
    ax = np.atleast_1d(ax)
    for a, (name, g) in zip(ax, df.groupby("ablation"), strict=False):
        g = g.sort_values("value")
        a.plot(g["value"], g["val_mean_px_all"], "o-", color=COLORS["snn"])
        a.set(xlabel=name, ylabel="validation mean error (px)")
        a.set_xscale("log" if name != "width_mult" else "linear")
        a.set_xticks(sorted(g["value"]))
        a.set_xticklabels([f"{v:g}" for v in sorted(g["value"])])
        if seeds:  # spread of the base configuration across 3 training seeds (best-val epoch)
            a.axhspan(min(seeds), max(seeds), color="gray", alpha=0.25, label="base: 3-seed range")
            a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "ablations.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "figures"))
    ap.add_argument("--split", default="heldout")
    ap.add_argument("--runs", nargs="*", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = args.runs or sorted(p.name for p in (RES / "runs").iterdir() if p.is_dir())
    training_curves(out, runs)
    for split in (args.split, "val"):
        comparison(out, runs, split)
        breakdown(out, runs, split)
    efficiency(out, runs)
    ablations(out)
    print("figures written to", out)


if __name__ == "__main__":
    main()
