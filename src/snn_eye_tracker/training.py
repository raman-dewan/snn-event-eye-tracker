"""Training loop shared by the ANN baseline and the spiking tracker."""

from __future__ import annotations

import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from snn_eye_tracker.config import representation
from snn_eye_tracker.data import (
    SequenceDataset,
    list_recordings,
    load_split,
    participant_split,
)
from snn_eye_tracker.evaluation import predict_frames, summarize_frames
from snn_eye_tracker.models import build_model

ROOT = Path(__file__).resolve().parents[2]


def git_commit() -> str:
    """Short hash of the current commit ('unknown' outside a repo)."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    """'auto' -> cuda if available else cpu."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def make_splits(cfg: dict) -> tuple[dict[str, list[str]], list[str]]:
    """Participant-level train/val/heldout names from the recordings on disk."""
    names = list_recordings(Path(cfg["data_dir"]), "train")
    max_rec = cfg["train"].get("max_recordings", 0)
    if max_rec:
        names = names[:max_rec]
    s = cfg["split"]
    return participant_split(names, s["n_val_subjects"], s["n_test_subjects"], s["seed"]), names


def run_training(cfg: dict, out_root: Path | None = None) -> Path:
    """Train, validate each epoch, keep the best-validation checkpoint, log everything.

    Writes ``results/runs/<name>/{config.yaml,metrics.csv,summary.json}`` and the checkpoint to
    ``runs/<name>.pt`` (git-ignored). Held-out participants are never touched here.
    """
    out_root = out_root or ROOT
    name = cfg["name"]
    run_dir = out_root / "results" / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_root / "runs" / f"{name}.pt"
    ckpt.parent.mkdir(exist_ok=True)
    seed_everything(cfg["seed"])
    device = resolve_device(cfg["device"])
    rep, n_bins = representation(cfg["model"])
    t = cfg["train"]

    splits, _ = make_splits(cfg)
    cache = Path(cfg["cache_dir"])
    train_recs = load_split(Path(cfg["data_dir"]), cache, splits["train"])
    val_recs = load_split(Path(cfg["data_dir"]), cache, splits["val"])
    train_ds = SequenceDataset(train_recs, t["seq_len"], t["stride"], rep, n_bins)
    if t["max_train_seqs"]:
        train_ds.index = train_ds.index[:: max(1, len(train_ds.index) // t["max_train_seqs"])]
    gen = torch.Generator().manual_seed(cfg["seed"])
    train_dl = DataLoader(
        train_ds,
        batch_size=t["batch_size"],
        shuffle=True,
        num_workers=t["num_workers"],
        drop_last=True,
        generator=gen,
        persistent_workers=t["num_workers"] > 0,
    )

    model = build_model(cfg["model"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"])
    w = torch.tensor([640 / 480, 1.0], device=device)  # same axis weighting as the official loss

    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                **cfg,
                "git_commit": git_commit(),
                "n_params": n_params,
                "splits": splits,
                "device_used": str(device),
            }
        )
    )
    log, best, t0 = [], float("inf"), time.time()
    for epoch in range(t["epochs"]):
        model.train()
        tot, nb = 0.0, 0
        for x, y, _ in train_dl:
            x, y = x.to(device), y.to(device)
            loss = (((model(x) - y[..., :2]) ** 2) * w).mean()
            opt.zero_grad()
            loss.backward()
            if t["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        row = {
            "epoch": epoch + 1,
            "train_loss": tot / max(nb, 1),
            "minutes": (time.time() - t0) / 60,
        }
        if (epoch + 1) % t["val_interval"] == 0 and val_recs:
            df = predict_frames(model, val_recs, rep, n_bins, device, t["seq_len"])
            m = summarize_frames(df)
            row.update({f"val_{k}": v for k, v in m.items()})
            if m["mean_px_all"] < best:
                best = m["mean_px_all"]
                torch.save({"model": model.state_dict(), "cfg": cfg}, ckpt)
        log.append(row)
        pd.DataFrame(log).to_csv(run_dir / "metrics.csv", index=False)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
        if t["max_minutes"] and (time.time() - t0) / 60 > t["max_minutes"]:
            print("time budget reached; stopping")
            break
    if not ckpt.exists():
        torch.save({"model": model.state_dict(), "cfg": cfg}, ckpt)
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "best_val_mean_px_all": best,
                "n_params": n_params,
                "epochs_run": len(log),
                "git_commit": git_commit(),
            },
            indent=2,
        )
    )
    return ckpt


def load_checkpoint(path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    """Rebuild a model from a checkpoint saved by :func:`run_training`."""
    blob = torch.load(path, map_location=device, weights_only=False)
    model = build_model(blob["cfg"]["model"]).to(device)
    model.load_state_dict(blob["model"])
    return model.eval(), blob["cfg"]
