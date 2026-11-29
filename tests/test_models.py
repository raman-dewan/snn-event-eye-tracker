import pytest
import torch
from torch import nn

from snn_eye_tracker.models import CNNGRU, SpikingTracker, _ones_conv_sops, build_model


def test_cnn_gru_shapes_and_feature_size_matches_official_baseline():
    m = CNNGRU(n_bins=3)
    assert m.feat == 36192  # same flattened feature size as the official CNN_GRU
    out = m(torch.randn(2, 4, 3, 60, 80))
    assert out.shape == (2, 4, 2)


def test_cnn_gru_streaming_equals_sequence():
    m = CNNGRU(n_bins=3, width_mult=0.25).eval()
    x = torch.randn(1, 5, 3, 60, 80)
    full = m(x)
    state, outs = None, []
    for t in range(5):
        y, state = m.step(x[:, t], state)
        outs.append(y)
    assert torch.allclose(full, torch.stack(outs, 1), atol=1e-5)


@pytest.mark.parametrize("recurrent", [False, True])
def test_snn_shapes_streaming_equals_sequence_and_spikes_are_binary(recurrent):
    m = SpikingTracker(n_bins=3, width_mult=0.25, recurrent=recurrent).eval()
    x = (torch.rand(2, 4, 3, 2, 60, 80) < 0.02).float()
    full = m(x)
    assert full.shape == (2, 4, 2)
    state, outs = None, []
    for t in range(4):
        y, state = m.step(x[:, t], state)
        outs.append(y)
    assert torch.allclose(full, torch.stack(outs, 1), atol=1e-5)


def test_snn_gradients_flow_through_surrogate():
    m = SpikingTracker(n_bins=2, width_mult=0.25)
    x = (torch.rand(1, 3, 2, 2, 60, 80) < 0.05).float()
    m(x).sum().backward()
    assert m.conv1.weight.grad is not None and m.conv1.weight.grad.abs().sum() > 0


def test_conv_sop_counter_hand_checked():
    conv = nn.Conv2d(1, 4, kernel_size=3, stride=1, padding=1)
    x = torch.zeros(1, 1, 5, 5)
    x[0, 0, 2, 2] = 1  # interior spike connects to 3x3 outputs in each of 4 channels
    assert _ones_conv_sops(x, conv) == 9 * 4
    x2 = torch.zeros(1, 1, 5, 5)
    x2[0, 0, 0, 0] = 1  # corner spike: only 2x2 outputs exist with padding
    assert _ones_conv_sops(x2, conv) == 4 * 4
    strided = nn.Conv2d(1, 2, kernel_size=3, stride=2, padding=1)
    assert (
        _ones_conv_sops(x, strided) == 2
    )  # only output (1, 1) of the stride-2 grid sees pixel (2, 2)
    ref = torch.nn.functional.conv2d(x, torch.ones(1, 1, 3, 3), stride=2, padding=1).sum() * 2
    assert _ones_conv_sops(x, strided) == ref.item()


def test_weighted_first_layer_counts_events_not_cells():
    conv = nn.Conv2d(2, 3, kernel_size=3, stride=1, padding=1)
    x = torch.zeros(1, 2, 5, 5)
    x[0, 1, 2, 2] = 4  # 4 events in the same cell
    assert _ones_conv_sops(x, conv, weighted=True) == 4 * 9 * 3
    assert _ones_conv_sops(x, conv, weighted=False) == 1 * 9 * 3


def test_snn_stats_counts_linear_and_resets():
    m = SpikingTracker(n_bins=1, width_mult=0.25).eval()
    m.collect_stats = True
    m(torch.zeros(1, 2, 1, 2, 60, 80))
    assert m.stats["label_steps"] == 2 and m.stats["sops_conv1"] == 0
    m.reset_stats()
    assert m.stats["label_steps"] == 0


def test_build_model():
    assert isinstance(build_model({"type": "cnn_gru"}), CNNGRU)
    assert isinstance(build_model({"type": "snn", "n_bins": 4}), SpikingTracker)
    with pytest.raises(ValueError):
        build_model({"type": "nope"})
