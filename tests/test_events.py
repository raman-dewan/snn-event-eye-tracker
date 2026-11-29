import numpy as np
import pytest

from snn_eye_tracker.events import count_tensor, downsample_xy, step_pointers, voxel_grid_tensor

W, H = 8, 6


def test_downsample_floor_division():
    x, y = downsample_xy(np.array([0, 7, 8, 639]), np.array([0, 8, 15, 479]), 8)
    assert x.tolist() == [0, 0, 1, 79] and y.tolist() == [0, 1, 1, 59]


def test_step_pointers():
    t = np.array([0, 5_000, 9_999, 10_000, 25_000])
    assert step_pointers(t, 3).tolist() == [0, 3, 4, 5]


def test_count_tensor_places_events_in_right_bin_polarity_and_pixel():
    # step 0 split in 2 bins of 5 ms; step 1 bins 5-10 ms offset by 10 ms
    t = np.array([100, 4_900, 5_100, 12_000, 19_999])
    x = np.array([1, 1, 2, 3, 7])
    y = np.array([0, 0, 5, 1, 5])
    p = np.array([1, 1, 0, 1, 0])
    out = count_tensor(t, x, y, p, first_step=0, n_steps=2, n_bins=2, width=W, height=H)
    assert out.shape == (2, 2, 2, H, W)
    assert out[0, 0, 1, 0, 1] == 2  # two positive events, step 0, bin 0, pixel (1, 0)
    assert out[0, 1, 0, 5, 2] == 1  # negative event in bin 1
    assert out[1, 0, 1, 1, 3] == 1  # step 1, bin 0
    assert out[1, 1, 0, 5, 7] == 1  # last microsecond of the window, bin 1
    assert out.sum() == 5


def test_count_tensor_ignores_events_outside_window_and_handles_empty():
    t = np.array([0, 30_000])
    out = count_tensor(t, np.array([0, 0]), np.array([0, 0]), np.array([1, 1]), 1, 1, 1, W, H)
    assert out.sum() == 0
    empty = np.array([], dtype=np.int64)
    assert count_tensor(empty, empty, empty, empty, 0, 2, 3, W, H).sum() == 0


def test_voxel_grid_matches_hand_computation():
    # one step, 3 bins. times rescaled between first (0) and last (9000) event: ts = 3*t/9000.
    t = np.array([0, 5_000, 9_000])
    x = np.array([0, 1, 2])
    y = np.array([0, 0, 0])
    p = np.array([1, 0, 1])
    v = voxel_grid_tensor(t, x, y, p, 0, 1, 3, W, H)
    assert v.shape == (1, 3, H, W)
    assert v[0, 0, 0, 0] == pytest.approx(1.0)  # ts = 0 -> all in bin 0
    ts = 3 * 5_000 / 9_000  # 1.667 -> bin 1 gets -(1 - .667), bin 2 gets -.667
    assert v[0, 1, 0, 1] == pytest.approx(-(1 - (ts - 1)))
    assert v[0, 2, 0, 1] == pytest.approx(-(ts - 1))
    assert v[0, :, 0, 2].sum() == 0  # last event has ts == n_bins and is dropped (official quirk)


def test_voxel_grid_single_event_step_and_empty_step():
    v = voxel_grid_tensor(
        np.array([12_000]), np.array([1]), np.array([1]), np.array([1]), 0, 2, 3, W, H
    )
    assert v[0].sum() == 0  # empty step
    assert v[1, 0, 1, 1] == 1.0  # single event: zero time span -> bin 0
