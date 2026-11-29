import pytest
import torch

from snn_eye_tracker.data import load_split
from snn_eye_tracker.efficiency import (
    E_ADD_PJ,
    E_MAC_PJ,
    ann_macs_per_step,
    count_params,
    cpu_latency_ms,
    energy_estimate_uj,
    snn_stats,
)
from snn_eye_tracker.models import CNNGRU, SpikingTracker
from snn_eye_tracker.synthetic import make_dataset


def test_ann_macs_match_hand_computation_for_baseline_architecture():
    m = ann_macs_per_step(CNNGRU(n_bins=3))
    assert m["conv1"] == 3 * 32 * 9 * 4800
    assert m["conv2"] == 32 * 64 * 9 * 4800
    assert m["conv3"] == 64 * 32 * 9 * 4800
    assert m["gru"] == 3 * (36192 * 128 + 128 * 128)
    assert m["fc"] == 256
    assert m["total_macs"] == pytest.approx(
        sum(m[k] for k in ("conv1", "conv2", "conv3", "gru", "fc"))
    )


def test_param_count_baseline_gru_dominates():
    gru = 3 * (36192 * 128 + 128 * 128 + 2 * 128)  # weights + both bias vectors
    convs = (3 * 32 * 9 + 32) + (32 * 64 * 9 + 64) + (64 * 32 * 9 + 32)
    assert count_params(CNNGRU(n_bins=3)) == gru + convs + (128 * 2 + 2)


def test_energy_arithmetic():
    assert E_MAC_PJ == pytest.approx(4.6)
    assert energy_estimate_uj(macs=1e6) == pytest.approx(4.6)
    assert energy_estimate_uj(sops=1e6) == pytest.approx(E_ADD_PJ)
    assert energy_estimate_uj(macs=1e6, sops=2e6, neuron_updates=1e6) == pytest.approx(
        4.6 + 1.8 + 4.6
    )


def test_snn_stats_on_synthetic_events_are_consistent(tmp_path):
    names = make_dataset(tmp_path / "raw", n_subjects=1, sessions=1, seconds=4.0, seed=5)
    recs = load_split(tmp_path / "raw", tmp_path / "cache", names)
    torch.manual_seed(0)
    model = SpikingTracker(n_bins=2, width_mult=0.25)
    st = snn_stats(model, recs, 2, torch.device("cpu"), seq_len=20, max_sequences=4, batch_size=2)
    assert st["sops_conv1"] > 0  # events drive the first layer
    assert 0.0 <= st["mean_rate"] <= 1.0 and all(0 <= st[f"rate_lif{i}"] <= 1 for i in range(1, 5))
    assert st["total_sops"] == pytest.approx(
        sum(st[f"sops_{k}"] for k in ("conv1", "conv2", "conv3", "fc1", "rec", "fc2"))
    )
    # neuron updates per label step = (neurons) x (bins)
    c1, c2, c3 = model.conv1.out_channels, model.conv2.out_channels, model.conv3.out_channels
    neurons = c1 * 30 * 40 + c2 * 15 * 20 + c3 * 8 * 10 + model.fc1.out_features
    assert st["neuron_updates"] == pytest.approx(neurons * 2)


def test_latency_is_positive_and_finite():
    r = cpu_latency_ms(SpikingTracker(n_bins=2, width_mult=0.25), "count", 2, n_iter=3)
    assert 0 < r["latency_ms_median"] < 1e4
