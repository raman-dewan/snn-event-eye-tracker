"""Efficiency analysis: parameters, MACs vs synaptic operations, spike rates, CPU latency, energy estimate.

Counting conventions (per 10 ms label step, i.e. per prediction):

* **ANN MACs**: multiply-accumulates of every conv / linear layer and the GRU (3 gates), dense, independent of
  the input. Element-wise gate non-linearities and the max-pool are not counted.
* **SNN synaptic operations (SOPs)**: accumulates triggered by an input spike (exact, from the measured spike
  trains; for the first layer, one per input *event*). Each LIF neuron additionally needs one membrane update
  (decay multiply + add) per simulation step, counted as ``neuron_updates`` and charged at MAC cost.
* **Energy (estimate only)**: ops x per-operation energy from Horowitz, "Computing's energy problem (and
  what we can do about it)", ISSCC 2014, 45 nm CMOS: 32-bit float add 0.9 pJ, multiply 3.7 pJ (MAC = 4.6 pJ).
  Memory access, data movement and neuromorphic hardware overheads are ignored, so absolute values are
  indicative only; the *ratio* depends on spike sparsity and on the assumption that spikes are exploited.
"""

from __future__ import annotations

import statistics
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from snn_eye_tracker.data import HEIGHT, WIDTH, Recording, SequenceDataset
from snn_eye_tracker.models import CNNGRU, SpikingTracker

E_ADD_PJ = 0.9  # 32-bit float add, Horowitz ISSCC 2014 (45 nm)
E_MULT_PJ = 3.7  # 32-bit float multiply
E_MAC_PJ = E_ADD_PJ + E_MULT_PJ


def count_params(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def ann_macs_per_step(model: CNNGRU, n_bins: int | None = None) -> dict[str, float]:
    """Dense multiply-accumulates for one label step of the CNN-GRU (batch 1)."""
    out: dict[str, float] = {}
    h, w = WIDTH, HEIGHT  # feature map after the axis swap is 80 x 60, convs keep the size
    for name in ("conv1", "conv2", "conv3"):
        c: nn.Conv2d = getattr(model, name)
        out[name] = float(
            c.in_channels * c.out_channels * c.kernel_size[0] * c.kernel_size[1] * h * w
        )
    out["gru"] = float(3 * (model.feat * model.hidden + model.hidden * model.hidden))
    out["fc"] = float(model.hidden * 2)
    out["total_macs"] = sum(out.values())
    return out


@torch.no_grad()
def snn_stats(
    model: SpikingTracker,
    recs: list[Recording],
    n_bins: int,
    device: torch.device,
    seq_len: int = 30,
    max_sequences: int = 64,
    batch_size: int = 8,
) -> dict[str, float]:
    """Measure SOPs per label step, per-layer spike rates and neuron updates on real inputs."""
    model.eval()
    ds = SequenceDataset(recs, seq_len, seq_len, "count", n_bins)
    ds.index = ds.index[:: max(1, len(ds.index) // max_sequences)][:max_sequences]
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False)
    model.reset_stats()
    model.collect_stats = True
    for x, _, _ in dl:
        model(x.to(device))
    model.collect_stats = False
    st = model.stats
    steps = st["label_steps"]  # counts label steps (batch elements x sequence length)
    out: dict[str, float] = {}
    layers = ("conv1", "conv2", "conv3", "fc1", "rec", "fc2")
    for k in layers:
        out[f"sops_{k}"] = st[f"sops_{k}"] / steps
    out["total_sops"] = sum(out[f"sops_{k}"] for k in layers)
    neurons = 0.0
    for k in ("lif1", "lif2", "lif3", "lif4"):
        out[f"rate_{k}"] = st[f"spikes_{k}"] / max(st[f"neuron_steps_{k}"], 1.0)
        neurons += st[f"neuron_steps_{k}"] / steps
    out["neuron_updates"] = neurons  # neuron-steps per label step = neurons x n_bins
    tot_spikes = sum(st[f"spikes_{k}"] for k in ("lif1", "lif2", "lif3", "lif4"))
    out["spikes_per_step"] = tot_spikes / steps
    out["mean_rate"] = tot_spikes / max(
        sum(st[f"neuron_steps_{k}"] for k in ("lif1", "lif2", "lif3", "lif4")), 1
    )
    return out


def energy_estimate_uj(macs: float = 0.0, sops: float = 0.0, neuron_updates: float = 0.0) -> float:
    """Energy per prediction in microjoules from op counts (see module docstring; estimate only)."""
    return (macs * E_MAC_PJ + sops * E_ADD_PJ + neuron_updates * E_MAC_PJ) * 1e-6


@torch.no_grad()
def cpu_latency_ms(
    model: nn.Module, representation: str, n_bins: int, n_iter: int = 100, threads: int = 1
) -> dict[str, float]:
    """Streaming CPU latency per label step: batch 1, state carried over, ``threads`` torch threads.

    Measures the model forward on an already-built input tensor (event-to-tensor conversion is not
    included). The input is a random sparse tensor with a realistic event density (~1 % of cells).
    """
    old = torch.get_num_threads()
    torch.set_num_threads(threads)
    model = model.cpu().eval()
    shape = (
        (1, n_bins, 2, HEIGHT, WIDTH) if representation == "count" else (1, n_bins, HEIGHT, WIDTH)
    )
    g = torch.Generator().manual_seed(0)
    x = (torch.rand(shape, generator=g) < 0.01).float()
    state = None
    for _ in range(10):  # warm-up
        _, state = model.step(x, state)
    times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        _, state = model.step(x, state)
        times.append((time.perf_counter() - t0) * 1e3)
    torch.set_num_threads(old)
    return {
        "latency_ms_median": statistics.median(times),
        "latency_ms_p95": float(np.percentile(times, 95)),
        "threads": float(threads),
    }
