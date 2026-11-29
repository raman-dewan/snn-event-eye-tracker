"""Frame-level evaluation of a trained model on a set of recordings."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from snn_eye_tracker.data import HEIGHT, WIDTH, Recording, SequenceDataset
from snn_eye_tracker.metrics import pixel_errors, speed_groups, summarize


@torch.no_grad()
def predict_frames(
    model: torch.nn.Module,
    recs: list[Recording],
    representation: str,
    n_bins: int,
    device: torch.device,
    seq_len: int = 30,
    batch_size: int = 16,
    num_workers: int = 0,
) -> pd.DataFrame:
    """Predict every label frame of ``recs`` (non-overlapping ``seq_len`` sequences, like the challenge).

    Returns one row per frame: recording, step, predicted and true (x, y) in 80x60 pixels, blink flag,
    and Euclidean error in pixels.
    """
    model.eval()
    ds = SequenceDataset(recs, seq_len, seq_len, representation, n_bins, cover_all=True)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    rows = []
    pos = 0
    for x, y, valid in dl:
        out = model(x.to(device)).cpu().numpy()
        for b in range(out.shape[0]):
            ri, s = ds.index[pos]
            pos += 1
            v = valid[b].numpy()
            n = int(v.sum())
            rows.append(
                pd.DataFrame(
                    {
                        "recording": recs[ri].name,
                        "step": np.arange(s, s + n),
                        "pred_x": out[b, :n, 0] * WIDTH,
                        "pred_y": out[b, :n, 1] * HEIGHT,
                        "true_x": y[b, :n, 0].numpy() * WIDTH,
                        "true_y": y[b, :n, 1].numpy() * HEIGHT,
                        "closed": y[b, :n, 2].numpy(),
                    }
                )
            )
    df = pd.concat(rows, ignore_index=True)
    pred = df[["pred_x", "pred_y"]].to_numpy() / [WIDTH, HEIGHT]
    true = df[["true_x", "true_y"]].to_numpy() / [WIDTH, HEIGHT]
    df["err_px"] = pixel_errors(pred, true)
    df["motion"] = speed_groups(true, df["closed"].to_numpy())
    return df


def summarize_frames(df: pd.DataFrame) -> dict[str, float]:
    """Official-style summary metrics of a per-frame table."""
    return summarize(df["err_px"].to_numpy(), df["closed"].to_numpy())


MOTION_NAMES = {0: "blink", 1: "slow (fixation-like)", 2: "fast (saccade-like)"}


def breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Mean error by proxy motion regime (label-speed based; *not* the dataset's task labels)."""
    g = df.groupby("motion")["err_px"].agg(["mean", "count"])
    g.index = [MOTION_NAMES[i] for i in g.index]
    return g
