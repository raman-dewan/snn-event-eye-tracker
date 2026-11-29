"""Event-to-tensor conversion.

Events are four equal-length arrays ``t`` (microseconds), ``x``, ``y`` (pixels), ``p`` (polarity,
0/1 unless stated). The 3ET+ labels are at 100 Hz, so everything is organised in *label steps* of
10 ms: label ``i`` belongs to the event window ``[t0 + i*10ms, t0 + (i+1)*10ms)`` where ``t0`` is
the first event of the recording (this mirrors how the official challenge code slices events).
"""

from __future__ import annotations

import numpy as np

STEP_US = 10_000  # one label step = 10 ms (100 Hz labels)


def downsample_xy(x: np.ndarray, y: np.ndarray, factor: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Spatially downsample pixel coordinates by an integer ``factor`` (floor division)."""
    return np.asarray(x) // factor, np.asarray(y) // factor


def step_pointers(t: np.ndarray, n_steps: int, step_us: int = STEP_US) -> np.ndarray:
    """Index of the first event of each label step; length ``n_steps + 1``.

    ``t`` must be sorted and measured from the recording's first event (``t[0] == 0``).
    Events of step ``i`` are ``t[ptr[i]:ptr[i+1]]``.
    """
    return np.searchsorted(t, np.arange(n_steps + 1, dtype=np.int64) * step_us, side="left")


def count_tensor(
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    p: np.ndarray,
    first_step: int,
    n_steps: int,
    n_bins: int,
    width: int,
    height: int,
    step_us: int = STEP_US,
) -> np.ndarray:
    """Per-polarity event counts in fixed time bins.

    Each label step is split into ``n_bins`` equal bins (bin width ``step_us / n_bins``).

    Args:
        t, x, y, p: events (``t`` relative to the recording start, ``p`` in {0, 1}); only events inside
            ``[first_step*step_us, (first_step + n_steps)*step_us)`` are used.
        first_step: index of the first label step.
        n_steps: number of consecutive label steps.
        n_bins: time bins per label step.

    Returns:
        float32 array of shape ``(n_steps, n_bins, 2, height, width)``; channel 0 = negative events
        (p = 0), channel 1 = positive events (p = 1).
    """
    out = np.zeros(n_steps * n_bins * 2 * height * width, dtype=np.float32)
    if len(t):
        rel = np.asarray(t, dtype=np.int64) - first_step * step_us
        keep = (rel >= 0) & (rel < n_steps * step_us)
        rel, xs, ys, ps = rel[keep], np.asarray(x)[keep], np.asarray(y)[keep], np.asarray(p)[keep]
        step = rel // step_us
        bin_ = (rel % step_us) * n_bins // step_us
        idx = ((((step * n_bins + bin_) * 2 + ps.astype(np.int64)) * height + ys) * width) + xs
        out += np.bincount(idx, minlength=out.size).astype(np.float32)
    return out.reshape(n_steps, n_bins, 2, height, width)


def voxel_grid_tensor(
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    p: np.ndarray,
    first_step: int,
    n_steps: int,
    n_bins: int,
    width: int,
    height: int,
    step_us: int = STEP_US,
) -> np.ndarray:
    """Signed event voxel grid per label step, as in the official challenge baseline.

    For every label step the event times are rescaled to ``[0, n_bins]`` between the *first and last
    event inside that step* (this is how the official code does it; it is a quirk, not the window
    boundaries), each event adds ``+/-1`` split bilinearly over the two nearest time bins, and
    polarity is signed (p=1 -> +1, p=0 -> -1). The last event of a step falls on ``ts == n_bins`` and
    is dropped, again as in the official code.

    Returns:
        float32 array of shape ``(n_steps, n_bins, height, width)``.
    """
    out = np.zeros(n_steps * n_bins * height * width, dtype=np.float64)
    if len(t):
        rel = np.asarray(t, dtype=np.int64) - first_step * step_us
        keep = (rel >= 0) & (rel < n_steps * step_us)
        rel, xs, ys = rel[keep], np.asarray(x)[keep], np.asarray(y)[keep]
        pol = np.where(np.asarray(p)[keep] > 0, 1.0, -1.0)
        step = rel // step_us
        if len(rel):
            first = np.searchsorted(step, np.arange(n_steps), side="left")
            last = np.searchsorted(step, np.arange(n_steps), side="right") - 1
            has = last >= first
            t_first = np.where(has, rel[np.minimum(first, len(rel) - 1)], 0)
            t_last = np.where(has, rel[np.clip(last, 0, len(rel) - 1)], 0)
            diff = (t_last - t_first).astype(np.float64)
            tf = t_first[step].astype(np.float64)
            df = diff[step]
            ts = np.where(df < 1e-6, 0.0, n_bins * (rel - tf) / np.where(df < 1e-6, 1.0, df))
            ti = ts.astype(np.int64)
            frac = ts - ti
            base = step * n_bins * height * width + ys * width + xs
            plane = height * width
            ok = ti < n_bins
            np.add.at(out, base[ok] + ti[ok] * plane, (pol * (1.0 - frac))[ok])
            ok = (ti + 1) < n_bins
            np.add.at(out, base[ok] + (ti[ok] + 1) * plane, (pol * frac)[ok])
    return out.astype(np.float32).reshape(n_steps, n_bins, height, width)
