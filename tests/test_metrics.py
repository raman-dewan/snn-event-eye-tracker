import numpy as np
import pytest

from snn_eye_tracker.metrics import pixel_errors, speed_groups, summarize


def test_pixel_errors_scale_to_80x60():
    pred = np.array([[0.5, 0.5], [0.5, 0.5]])
    true = np.array([[0.5 + 3 / 80, 0.5 + 4 / 60], [0.5, 0.5]])
    e = pixel_errors(pred, true)
    assert e == pytest.approx([5.0, 0.0])


def test_summarize_all_vs_open_and_p_accuracy():
    err = np.array([1.0, 6.0, 12.0, 20.0])
    closed = np.array([0, 0, 0, 1])
    s = summarize(err, closed)
    assert s["mean_px_all"] == pytest.approx(9.75)
    assert s["mean_px_open"] == pytest.approx((1 + 6 + 12) / 3)
    assert s["p5_all"] == 0.25 and s["p10_all"] == 0.5 and s["p15_all"] == 0.75
    assert s["p10_open"] == pytest.approx(2 / 3)
    assert s["n_open"] == 3


def test_speed_groups_assigns_blink_slow_fast():
    pos = np.zeros((6, 2))
    pos[:, 0] = np.array([0, 0, 0, 10, 20, 20]) / 80  # fast move in the middle
    closed = np.array([0, 0, 0, 0, 0, 1])
    g = speed_groups(pos, closed)
    assert g[5] == 0 and g[0] == 1 and g[3] == 2 and g[4] == 2
