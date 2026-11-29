"""Pupil-tracking metrics (pixel units on the 80x60 grid, the official challenge scale)."""

from __future__ import annotations

import numpy as np

WIDTH, HEIGHT = 80, 60
THRESHOLDS = (5, 10, 15)


def pixel_errors(
    pred_norm: np.ndarray, target_norm: np.ndarray, width: int = WIDTH, height: int = HEIGHT
) -> np.ndarray:
    """Euclidean error in pixels per frame.

    Args:
        pred_norm, target_norm: arrays ``(..., 2)`` of (x, y) normalised to [0, 1] (x/width, y/height).
    """
    d = np.asarray(pred_norm, float)[..., :2] - np.asarray(target_norm, float)[..., :2]
    d = d.reshape(-1, 2) * np.array([width, height])
    return np.hypot(d[:, 0], d[:, 1])


def summarize(
    err: np.ndarray, closed: np.ndarray | None = None, thresholds: tuple[int, ...] = THRESHOLDS
) -> dict[str, float]:
    """Mean error and p-accuracy over all frames and over open-eye frames only.

    * ``mean_px_all``: mean Euclidean error over every frame (what the official training log and
      Kaggle's "average Euclidean distance" describe; whether Kaggle excludes blinks is not documented).
    * ``mean_px_open``: same, excluding frames labelled as a blink.
    * ``p{k}_all`` / ``p{k}_open``: fraction of frames with error < k px.
    """
    err = np.asarray(err, float).ravel()
    out: dict[str, float] = {"n_frames": float(err.size), "mean_px_all": float(np.mean(err))}
    for k in thresholds:
        out[f"p{k}_all"] = float(np.mean(err < k))
    if closed is not None:
        open_ = np.asarray(closed).ravel() < 0.5
        out["n_open"] = float(open_.sum())
        out["mean_px_open"] = float(np.mean(err[open_])) if open_.any() else float("nan")
        for k in thresholds:
            out[f"p{k}_open"] = float(np.mean(err[open_] < k)) if open_.any() else float("nan")
    return out


def speed_groups(
    target_norm: np.ndarray, closed: np.ndarray, fast_px_per_step: float = 1.0
) -> np.ndarray:
    """Proxy motion regime per frame from the *label* speed (not the dataset's task labels).

    Returns an int array: 0 = blink, 1 = slow/fixation-like (label speed below ``fast_px_per_step`` px
    per 10 ms on the 80x60 grid), 2 = fast (saccade-like). Speed is the central difference of
    consecutive labels within the sequence, so it is an approximation.
    """
    pos = np.asarray(target_norm, float)[..., :2].reshape(-1, 2) * np.array([WIDTH, HEIGHT])
    v = np.zeros(len(pos))
    if len(pos) > 2:
        d = pos[2:] - pos[:-2]
        v[1:-1] = np.hypot(d[:, 0], d[:, 1]) / 2.0
        v[0], v[-1] = v[1], v[-2]
    g = np.where(v >= fast_px_per_step, 2, 1)
    g[np.asarray(closed).ravel() > 0.5] = 0
    return g
