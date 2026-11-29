"""ANN baseline (CNN + GRU) and the spiking tracker (conv LIF network, snnTorch).

Both models map a sequence of event tensors to one (x, y) per 10 ms label step, normalised to
[0, 1] (x / 80, y / 60), keep state across the sequence, and expose a ``step`` method for
streaming inference (used for latency measurements).
"""

from __future__ import annotations

import snntorch as snn
import torch
import torch.nn as nn
import torch.nn.functional as F
from snntorch import surrogate

from snn_eye_tracker.data import HEIGHT, WIDTH


class CNNGRU(nn.Module):
    """Official-baseline architecture: 3 convs, max-pool, GRU(128), linear head.

    The input is the signed voxel grid ``(B, L, n_bins, H, W)``. As in the official code the
    height/width axes are swapped before the convolutions (so the feature map is 80 x 60); this does
    not change the function class, but keeps the flattened feature size at 36192 for 3 bins.
    """

    def __init__(self, n_bins: int = 3, hidden: int = 128, width_mult: float = 1.0):
        super().__init__()
        c1, c2, c3 = (max(1, round(c * width_mult)) for c in (32, 64, 32))
        self.conv1 = nn.Conv2d(n_bins, c1, 3, 1, 1)
        self.conv2 = nn.Conv2d(c1, c2, 3, 1, 1)
        self.conv3 = nn.Conv2d(c2, c3, 3, 1, 1)
        self.pool = nn.MaxPool2d(3, 2)
        feat = c3 * ((WIDTH - 3) // 2 + 1) * ((HEIGHT - 3) // 2 + 1)
        self.gru = nn.GRU(feat, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 2)
        self.feat, self.hidden = feat, hidden

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """(N, n_bins, H, W) -> (N, feat)."""
        x = x.permute(0, 1, 3, 2)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        return self.pool(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, length = x.shape[:2]
        f = self.features(x.flatten(0, 1)).view(b, length, -1)
        h, _ = self.gru(f)
        return self.fc(h)

    def step(self, x: torch.Tensor, state: torch.Tensor | None = None):
        """One label step: ``x`` (B, n_bins, H, W) -> ((B, 2), new hidden state)."""
        f = self.features(x).unsqueeze(1)
        h, new = self.gru(f, state)
        return self.fc(h[:, 0]), new


def _ones_conv_sops(spikes_in: torch.Tensor, conv: nn.Conv2d, weighted: bool = False) -> float:
    """Exact accumulate count of an event-driven conv: every input spike contributes one
    accumulate to each output it connects to (zero padding contributes nothing).

    With ``weighted=True`` the input holds event *counts* (first layer), and a cell with count ``c``
    is ``c`` events, i.e. ``c`` accumulates per connection; otherwise a non-zero cell is one spike.
    """
    cells = spikes_in.abs() if weighted else (spikes_in != 0).float()
    s = cells.sum(1, keepdim=True)  # (N, 1, H, W): spikes (or events) per pixel over channels
    k = torch.ones(1, 1, *conv.kernel_size, device=s.device)
    per_out_pos = F.conv2d(s, k, stride=conv.stride, padding=conv.padding)
    # dilation is 1 here; each output position of every output channel sums its non-zero inputs
    return float(per_out_pos.sum().item() * conv.out_channels)


class SpikingTracker(nn.Module):
    """Compact convolutional spiking network with leaky integrate-and-fire (LIF) neurons.

    ``conv(5, s2) -> LIF -> conv(3, s2) -> LIF -> conv(3, s2) -> LIF -> fc -> LIF [-> recurrent]
    -> linear -> leaky-integrator readout``. Input per label step: ``n_bins`` per-polarity count
    frames, presented one bin per simulation time step. Membrane potentials persist across
    all bins and label steps of a sequence; the output of a label step is the mean readout
    membrane over its bins. Trained with surrogate gradients (fast sigmoid) through time.

    Args:
        n_bins: time bins (simulation steps) per label step.
        width_mult: multiplier on all channel / hidden widths (for the width ablation).
        beta: initial LIF membrane decay per bin (learnable per layer).
        recurrent: add a linear recurrent connection on the hidden spiking layer.
    """

    def __init__(
        self,
        n_bins: int = 5,
        width_mult: float = 1.0,
        beta: float = 0.9,
        recurrent: bool = False,
        threshold: float = 1.0,
        slope: float = 25.0,
    ):
        super().__init__()
        c1, c2, c3, hid = (max(1, round(c * width_mult)) for c in (16, 32, 64, 128))
        grad = surrogate.fast_sigmoid(slope=slope)
        self.n_bins, self.recurrent = n_bins, recurrent
        self.conv1 = nn.Conv2d(2, c1, 5, 2, 2)
        self.conv2 = nn.Conv2d(c1, c2, 3, 2, 1)
        self.conv3 = nn.Conv2d(c2, c3, 3, 2, 1)
        self.fc1 = nn.Linear(c3 * 8 * 10, hid)
        self.rec = nn.Linear(hid, hid, bias=False) if recurrent else None
        self.fc2 = nn.Linear(hid, 2)
        nn.init.constant_(self.fc2.bias, 0.5)
        kw = {"threshold": threshold, "spike_grad": grad, "learn_beta": True}
        self.lif1 = snn.Leaky(beta=beta, **kw)
        self.lif2 = snn.Leaky(beta=beta, **kw)
        self.lif3 = snn.Leaky(beta=beta, **kw)
        self.lif4 = snn.Leaky(beta=beta, **kw)
        self.readout_logit_beta = nn.Parameter(torch.tensor(2.2))  # sigmoid(2.2) ~ 0.9
        self.collect_stats = False
        self.reset_stats()

    # ----- statistics for the efficiency analysis -----
    def reset_stats(self) -> None:
        """Clear accumulated synaptic-operation and spike statistics."""
        self.stats: dict[str, float] = {
            "label_steps": 0.0,
            **{f"sops_{k}": 0.0 for k in ("conv1", "conv2", "conv3", "fc1", "rec", "fc2")},
            **{f"spikes_{k}": 0.0 for k in ("lif1", "lif2", "lif3", "lif4")},
            **{f"neuron_steps_{k}": 0.0 for k in ("lif1", "lif2", "lif3", "lif4")},
        }

    def _count(self, name: str, layer, x: torch.Tensor, weighted: bool = False) -> None:
        if not self.collect_stats:
            return
        if isinstance(layer, nn.Conv2d):
            self.stats[f"sops_{name}"] += _ones_conv_sops(x, layer, weighted)
        else:  # linear: each non-zero input drives every output neuron
            self.stats[f"sops_{name}"] += float((x != 0).sum().item() * layer.out_features)

    def _spk(self, name: str, spk: torch.Tensor) -> None:
        if self.collect_stats:
            self.stats[f"spikes_{name}"] += float(spk.sum().item())
            self.stats[f"neuron_steps_{name}"] += float(spk.numel())

    # ----- dynamics -----
    def init_state(self, batch: int, device) -> dict[str, torch.Tensor]:
        """Zero membrane potentials (and previous hidden spikes) for ``batch`` sequences."""
        z = lambda *s: torch.zeros(batch, *s, device=device)  # noqa: E731
        c1, c2, c3 = self.conv1.out_channels, self.conv2.out_channels, self.conv3.out_channels
        hid = self.fc1.out_features
        return {
            "m1": z(c1, 30, 40),
            "m2": z(c2, 15, 20),
            "m3": z(c3, 8, 10),
            "m4": z(hid),
            "s4": z(hid),
            "ro": z(2) + 0.5,
        }

    def step(self, x: torch.Tensor, state: dict[str, torch.Tensor] | None = None):
        """One label step. ``x``: (B, n_bins, 2, H, W) -> ((B, 2) coordinates, new state)."""
        if state is None:
            state = self.init_state(x.shape[0], x.device)
        m1, m2, m3, m4, s4, ro = (state[k] for k in ("m1", "m2", "m3", "m4", "s4", "ro"))
        beta_ro = torch.sigmoid(self.readout_logit_beta)
        outs = []
        for b in range(x.shape[1]):
            xb = x[:, b]
            self._count("conv1", self.conv1, xb, weighted=True)  # input = event counts
            s1, m1 = self.lif1(self.conv1(xb), m1)
            self._count("conv2", self.conv2, s1)
            s2, m2 = self.lif2(self.conv2(s1), m2)
            self._count("conv3", self.conv3, s2)
            s3, m3 = self.lif3(self.conv3(s2), m3)
            flat = s3.flatten(1)
            self._count("fc1", self.fc1, flat)
            cur = self.fc1(flat)
            if self.rec is not None:
                self._count("rec", self.rec, s4)
                cur = cur + self.rec(s4)
            s4, m4 = self.lif4(cur, m4)
            self._count("fc2", self.fc2, s4)
            ro = beta_ro * ro + (1 - beta_ro) * self.fc2(s4)
            outs.append(ro)
            for n, s in (("lif1", s1), ("lif2", s2), ("lif3", s3), ("lif4", s4)):
                self._spk(n, s)
        self.stats["label_steps"] += x.shape[0]
        new = {"m1": m1, "m2": m2, "m3": m3, "m4": m4, "s4": s4, "ro": ro}
        return torch.stack(outs).mean(0), new

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: (B, L, n_bins, 2, H, W) -> (B, L, 2)."""
        state = None
        out = []
        for t in range(x.shape[1]):
            y, state = self.step(x[:, t], state)
            out.append(y)
        return torch.stack(out, 1)


def build_model(cfg: dict) -> nn.Module:
    """Create a model from the ``model`` section of a config."""
    kind = cfg["type"]
    if kind == "cnn_gru":
        return CNNGRU(cfg.get("n_bins", 3), cfg.get("hidden", 128), cfg.get("width_mult", 1.0))
    if kind == "snn":
        return SpikingTracker(
            cfg.get("n_bins", 5),
            cfg.get("width_mult", 1.0),
            cfg.get("beta", 0.9),
            cfg.get("recurrent", False),
        )
    raise ValueError(f"unknown model type {kind!r}")
