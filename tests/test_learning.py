"""A tiny spiking model must learn to track a synthetic moving blob better than a constant guess."""

import numpy as np
import torch

from snn_eye_tracker.data import SequenceDataset, load_split
from snn_eye_tracker.models import SpikingTracker
from snn_eye_tracker.synthetic import make_dataset


def test_tiny_snn_learns_synthetic_blob(tmp_path):
    names = make_dataset(tmp_path / "raw", n_subjects=2, sessions=1, seconds=12.0, seed=3)
    recs = load_split(tmp_path / "raw", tmp_path / "cache", names)
    train = SequenceDataset(recs[:1], length=20, stride=10, representation="count", n_bins=2)
    test = SequenceDataset(recs[1:], length=20, stride=20, representation="count", n_bins=2)
    torch.manual_seed(0)
    model = SpikingTracker(n_bins=2, width_mult=0.25)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)

    def batch(ds, idx):
        items = [ds[i] for i in idx]
        return torch.stack([a for a, _, _ in items]), torch.stack([b for _, b, _ in items])

    def mean_err(ds):
        model.eval()
        with torch.no_grad():
            x, y = batch(ds, range(len(ds)))
            d = (model(x) - y[..., :2]) * torch.tensor([80.0, 60.0])
            return d.norm(dim=-1).mean().item()

    ys = torch.cat([train[i][1] for i in range(len(train))])[:, :2]
    const = (
        (
            (torch.cat([test[i][1] for i in range(len(test))])[:, :2] - ys.mean(0))
            * torch.tensor([80.0, 60.0])
        )
        .norm(dim=-1)
        .mean()
        .item()
    )
    rng = np.random.default_rng(0)
    model.train()
    for _ in range(250):
        x, y = batch(train, rng.choice(len(train), 6, replace=False))
        loss = ((model(x) - y[..., :2]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    assert mean_err(test) < 0.9 * const, (mean_err(test), const)
