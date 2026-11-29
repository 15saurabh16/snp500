"""The magnitude (z) and own-history (h) feature functions and the live signal's history handling."""

import datetime as dt
from collections import deque

import numpy as np

from snp500.extras import CLIP, MIN_HISTORY, ExtendedModelSignal, cross_sectional_z, own_history_z


def test_cross_sectional_z_is_robust_clipped_and_handles_missing():
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(300, 4))
    raw[0, 0] = 1e9
    raw[1, 1] = np.nan
    z = cross_sectional_z(raw)
    assert np.isfinite(z).all() and np.abs(z).max() <= CLIP
    assert z[0, 0] == CLIP and z[1, 1] == 0.0
    assert abs(np.median(z[:, 2])) < 0.2


def test_own_history_z_matches_a_manual_calculation_and_needs_enough_history():
    rng = np.random.default_rng(1)
    previous = deque((rng.normal(size=(10, 3)) * [1, 5, 0.1] + [0, 10, -2] for _ in range(30)), maxlen=60)
    idx = np.array([1, 4, 7])
    raw = np.array([[0.5, 10.0, -2.0], [3.0, 40.0, -1.0], [-1.0, 10.0, -2.0]])
    stack = np.stack(previous)[:, idx]
    expected = np.clip((raw - stack.mean(0)) / stack.std(0), -CLIP, CLIP)
    assert np.allclose(own_history_z(raw, previous, idx), expected)
    short = deque(list(previous)[: MIN_HISTORY - 1])
    assert not own_history_z(raw, short, idx).any()


def test_a_days_own_values_enter_the_history_only_on_the_next_day():
    signal = ExtendedModelSignal(model=None)
    day1, day2 = dt.date(2025, 1, 2), dt.date(2025, 1, 3)
    signal._flush(day1)
    signal._pending = {30: np.ones((5, 3))}
    signal._flush(day1)
    assert not signal.previous
    signal._flush(day2)
    assert len(signal.previous[30]) == 1 and not signal._pending


def test_unsupported_feature_sets_are_refused():
    for bad in ("rank", "rank+z", "rank+h", "rank+z+h+m"):
        try:
            ExtendedModelSignal(model=None, features=bad)
        except ValueError:
            continue
        raise AssertionError(bad)
