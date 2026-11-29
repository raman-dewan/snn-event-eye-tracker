"""A tiny spiking model must learn to track a moving synthetic blob far better than a constant guess.

SNN training from a random init occasionally stalls at a constant output (silent network), so the test
tries up to three seeds and requires that one of them learns; a model that cannot learn at all fails all three.
"""

import numpy as np
import torch

from snn_eye_tracker.data import SequenceDataset, load_split
from snn_eye_tracker.models import SpikingTracker
from snn_eye_tracker.synthetic import write_trajectory_recording


def _blob(freq: float, phase: float, n: int = 800) -> np.ndarray:
    t = np.arange(n) / 100
    return np.stack(
        [
            320 + 180 * np.sin(2 * np.pi * freq * t + phase),
            240 + 120 * np.sin(2 * np.pi * freq * 1.3 * t + phase),
        ],
        1,
    )


def _batch(ds, idx):
    items = [ds[i] for i in idx]
    return torch.stack([a for a, _, _ in items]), torch.stack([b for _, b, _ in items])


def _train_and_score(train, test, seed: int) -> tuple[float, float]:
    xt, yt = _batch(test, range(len(test)))
    mean_target = _batch(train, range(len(train)))[1][..., :2].reshape(-1, 2).mean(0)
    scale = torch.tensor([80.0, 60.0])
    const = ((yt[..., :2] - mean_target) * scale).norm(dim=-1).mean().item()
    torch.manual_seed(seed)
    model = SpikingTracker(n_bins=2, width_mult=0.5)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    rng = np.random.default_rng(seed)
    for _ in range(150):
        x, y = _batch(train, rng.choice(len(train), 6, replace=False))
        loss = ((model(x) - y[..., :2]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    with torch.no_grad():
        err = ((model(xt) - yt[..., :2]) * scale).norm(dim=-1).mean().item()
    return err, const


def test_tiny_snn_learns_moving_blob(tmp_path):
    write_trajectory_recording(tmp_path / "raw", "train", "1_1", _blob(0.5, 0.0), seed=1)
    write_trajectory_recording(tmp_path / "raw", "train", "2_1", _blob(0.4, 1.0), seed=2)
    recs = load_split(tmp_path / "raw", tmp_path / "cache", ["1_1", "2_1"])
    train = SequenceDataset(recs[:1], 20, 10, "count", 2)
    test = SequenceDataset(recs[1:], 20, 20, "count", 2)
    results = []
    for seed in range(3):
        err, const = _train_and_score(train, test, seed)
        results.append((err, const))
        if err < 0.6 * const:
            return
    raise AssertionError(f"no seed learned: (error, constant-guess error) = {results}")
