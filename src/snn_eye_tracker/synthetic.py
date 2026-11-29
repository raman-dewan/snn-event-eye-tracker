"""Synthetic event recordings in the same on-disk format as 3ET+.

A dark disc ("pupil") moves over a bright background. Events fire on its boundary: the leading edge
(dark entering a pixel) emits negative events, the trailing edge positive events, plus uniform
background noise. The trajectory alternates fixations, saccades and smooth pursuit, with occasional
blinks (no pupil events, ``close=1``). It exists to test the pipeline without the real dataset and
to give tiny models something learnable; it says nothing about real-data performance.

On-disk layout (mirrors the challenge): ``<root>/<split>/<name>/<name>.h5`` with an ``events``
dataset of fields (t, x, y, p) at 640x480, and ``label.txt`` with one ``(x, y, close)`` line per
10 ms (``label_zeros.txt`` with zeros for the unlabelled test split).
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

SENSOR_W, SENSOR_H = 640, 480
EVENT_H5_DTYPE = np.dtype([("t", "<u8"), ("x", "<u8"), ("y", "<u8"), ("p", "<u8")])


def make_trajectory(n_steps: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Pupil centre per 10 ms step in sensor pixels, and a 0/1 blink flag."""
    pos = np.zeros((n_steps, 2))
    cur = np.array([SENSOR_W / 2, SENSOR_H / 2]) + rng.normal(0, 30, 2)
    i = 0
    while i < n_steps:
        kind = rng.choice(["fix", "sac", "pursuit"], p=[0.45, 0.35, 0.2])
        if kind == "fix":
            n = int(rng.integers(15, 60))
            pos[i : i + n] = cur
        elif kind == "sac":
            n = int(rng.integers(3, 6))
            tgt = np.clip(cur + rng.normal(0, 120, 2), [120, 100], [SENSOR_W - 120, SENSOR_H - 100])
            tau = np.linspace(0, 1, n + 1)[1:]
            s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
            pos[i : i + n] = cur + np.outer(s, tgt - cur)[: len(pos[i : i + n])]
            cur = tgt
        else:
            n = int(rng.integers(30, 80))
            tgt = np.clip(cur + rng.normal(0, 80, 2), [120, 100], [SENSOR_W - 120, SENSOR_H - 100])
            tau = np.linspace(0, 1, n + 1)[1:]
            pos[i : i + n] = cur + np.outer(tau, tgt - cur)[: len(pos[i : i + n])]
            cur = tgt
        i += n
    closed = np.zeros(n_steps)
    for _ in range(max(1, n_steps // 600)):
        a = int(rng.integers(0, max(1, n_steps - 20)))
        closed[a : a + int(rng.integers(8, 20))] = 1.0
    return pos, closed


def render_events(
    pos: np.ndarray,
    closed: np.ndarray,
    rng: np.random.Generator,
    radius: float = 40.0,
    events_per_px: float = 18.0,
    noise_per_step: int = 40,
    t0_us: int = 1_000_000,
) -> np.ndarray:
    """Events for a trajectory; returns a structured array (``EVENT_H5_DTYPE``) sorted by time."""
    n = len(pos)
    ts, xs, ys, ps = [], [], [], []
    prev = pos[0]
    for i in range(n):
        v = pos[i] - prev
        prev = pos[i]
        speed = float(np.hypot(*v))
        k = 0 if closed[i] else rng.poisson(events_per_px * speed + 0.5)
        if k:
            theta = rng.uniform(0, 2 * np.pi, k)
            nrm = np.stack([np.cos(theta), np.sin(theta)], 1)
            lead = nrm @ v > 0  # edge moving outward along the motion direction
            # keep events on the half of the boundary that actually sweeps new pixels
            sweep = rng.uniform(0, 1, k) < np.abs(nrm @ v) / (speed + 1e-9)
            theta, nrm, lead = theta[sweep], nrm[sweep], lead[sweep]
            px = pos[i, 0] + radius * nrm[:, 0] + rng.normal(0, 1.5, len(theta))
            py = pos[i, 1] + radius * nrm[:, 1] + rng.normal(0, 1.5, len(theta))
            ts.append(i * 10_000 + rng.integers(0, 10_000, len(theta)))
            xs.append(px)
            ys.append(py)
            ps.append((~lead).astype(np.int64))  # leading edge -> OFF (0), trailing -> ON (1)
        m = rng.poisson(noise_per_step)
        if m:
            ts.append(i * 10_000 + rng.integers(0, 10_000, m))
            xs.append(rng.uniform(0, SENSOR_W, m))
            ys.append(rng.uniform(0, SENSOR_H, m))
            ps.append(rng.integers(0, 2, m))
    t = np.concatenate(ts)
    x = np.clip(np.concatenate(xs), 0, SENSOR_W - 1).astype(np.int64)
    y = np.clip(np.concatenate(ys), 0, SENSOR_H - 1).astype(np.int64)
    p = np.concatenate(ps).astype(np.int64)
    order = np.argsort(t, kind="stable")
    ev = np.zeros(len(t), EVENT_H5_DTYPE)
    ev["t"], ev["x"], ev["y"], ev["p"] = t[order] + t0_us, x[order], y[order], p[order]
    return ev


def write_recording(
    root: Path, split: str, name: str, seconds: float, seed: int, labelled: bool = True
) -> None:
    """Generate one recording and write it to disk in the challenge layout."""
    rng = np.random.default_rng(seed)
    n = int(seconds * 100)
    pos, closed = make_trajectory(n, rng)
    ev = render_events(pos, closed, rng)
    d = Path(root) / split / name
    d.mkdir(parents=True, exist_ok=True)
    with h5py.File(d / f"{name}.h5", "w") as f:
        f.create_dataset("events", data=ev)
    fname = "label.txt" if labelled else "label_zeros.txt"
    with open(d / fname, "w") as f:
        for (x, y), c in zip(pos, closed, strict=True):
            if labelled:
                f.write(f"({x}, {y}, {int(c)})\n")
            else:
                f.write("(0.0, 0.0, 0)\n")


def make_dataset(
    root: Path, n_subjects: int = 6, sessions: int = 2, seconds: float = 20.0, seed: int = 0
) -> list[str]:
    """Write ``n_subjects`` x ``sessions`` labelled recordings under ``<root>/train``.

    Returns the recording names (``"<subject>_<session>"``, subjects numbered from 1).
    """
    names = []
    for s in range(1, n_subjects + 1):
        for r in range(1, sessions + 1):
            name = f"{s}_{r}"
            write_recording(root, "train", name, seconds, seed=seed * 1000 + s * 10 + r)
            names.append(name)
    return names


def write_trajectory_recording(
    root: Path, split: str, name: str, pos: np.ndarray, seed: int = 0
) -> None:
    """Write a recording for an explicit pupil trajectory (``(n, 2)`` sensor pixels, no blinks)."""
    rng = np.random.default_rng(seed)
    ev = render_events(pos, np.zeros(len(pos)), rng)
    d = Path(root) / split / name
    d.mkdir(parents=True, exist_ok=True)
    with h5py.File(d / f"{name}.h5", "w") as f:
        f.create_dataset("events", data=ev)
    with open(d / "label.txt", "w") as f:
        for x, y in pos:
            f.write(f"({x}, {y}, 0)\n")
