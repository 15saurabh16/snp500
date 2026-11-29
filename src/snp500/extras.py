"""Magnitude and own-history feature blocks, shared by the training build and live trading, and the signal that uses them.

z  (cross_sectional_z): how far each stock's raw feature value is from the other stocks at that moment, on a signed-log scale,
   as a robust z-score (median and 1.4826 x median absolute deviation) clipped at +-3. The rank features keep only the order.
h  (own_history_z): each stock's raw value against its own previous 60 sessions at the same decision time (today excluded; at
   least 20 sessions needed), clipped at +-3.

The functions are used unchanged by scripts/build_extras.py (which wrote the training tables) and by `ExtendedModelSignal`, so the
two cannot drift apart. Values are rounded to float16 before use, as in the training tables.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from snp500.data import DayPanel
from snp500.dataset import SAMPLE_BARS
from snp500.features import normalize, raw_features
from snp500.history import History
from snp500.models import MIN_CROSS_SECTION

HISTORY_DAYS, MIN_HISTORY, CLIP = 60, 20, 3.0


def cross_sectional_z(raw: np.ndarray) -> np.ndarray:
    t = np.sign(raw) * np.log1p(np.abs(raw))
    with np.errstate(all="ignore"):
        median = np.nanmedian(t, axis=0)
        mad = 1.4826 * np.nanmedian(np.abs(t - median), axis=0)
        z = (t - median) / np.where(mad > 1e-12, mad, np.nan)
    return np.clip(np.nan_to_num(z, nan=0.0, posinf=CLIP, neginf=-CLIP), -CLIP, CLIP)


def own_history_z(raw: np.ndarray, previous: deque, idx: np.ndarray) -> np.ndarray:
    """`raw` holds the member stocks (rows `idx` of the full symbol axis); `previous` holds earlier days over all symbols."""
    if len(previous) < MIN_HISTORY:
        return np.zeros_like(raw)
    stack = np.stack(previous)[:, idx]
    with np.errstate(all="ignore"):
        seen = np.isfinite(stack).sum(axis=0)
        mean, std = np.nanmean(stack, axis=0), np.nanstd(stack, axis=0)
        z = (raw - mean) / np.where(std > 1e-12, std, np.nan)
    z = np.where(seen >= MIN_HISTORY, z, 0.0)
    return np.clip(np.nan_to_num(z, nan=0.0, posinf=CLIP, neginf=-CLIP), -CLIP, CLIP)


class ExtendedModelSignal:
    """Scores the liquid universe with a model that reads the standard ranks plus the z and h blocks (feature set "rank+z+h").

    Built for books that decide once a day. On early-close days the decision bar (30 bars before the close) is not one of the 12
    training times, so the features of the latest training time at or before it are used, which matches rows the training table does have. At each call it also computes the raw features at every earlier decision time of the
    same day, because the h block compares a stock with its own past values *at the same decision time* and the half-day decision
    bar differs from the usual one. Those values are added to the per-time histories only when the next day begins, so a day's own
    features never enter its own history. Run it through the warm-up days (the simulator does) so the histories fill up.
    """

    # Sessions of history needed before the first scored day for the h block to equal the training table exactly: the 250-day momentum
    # exists only after 251 sessions and its own-history then fills 60 values. `snp500 evaluate` raises --warmup-days to this automatically.
    warmup_days = 320

    def __init__(self, model, features: str = "rank+z+h", universe_size: int = 300):
        parts = set(features.split("+")[1:])
        if features.split("+")[0] != "rank" or parts != {"z", "h"}:
            raise ValueError(f"unsupported feature set {features!r}; this signal builds rank+z+h")
        self.model, self.features_name, self.universe_size = model, features, universe_size
        self.previous: dict[int, deque] = {}
        self._pending: dict[int, np.ndarray] = {}
        self._pending_date = None

    def _flush(self, date) -> None:
        if self._pending_date is not None and date != self._pending_date:
            for bar, raw_all in self._pending.items():
                self.previous.setdefault(bar, deque(maxlen=HISTORY_DAYS)).append(raw_all)
            self._pending = {}
        self._pending_date = date

    def features(self, panel: DayPanel, t: int, history: History):
        """The model input for the stocks eligible at bar t: (matrix, member mask). Matrix is None when too few stocks qualify."""
        self._flush(panel.date)
        universe = history.universe(self.universe_size)
        if not universe.any():
            return None, np.zeros(panel.close.shape[1], dtype=bool)
        score_bar = max([b for b in SAMPLE_BARS if b <= t], default=t)
        members_t = universe & panel.traded[score_bar]
        matrix = None
        for bar in sorted({*SAMPLE_BARS, score_bar}):
            if bar > score_bar or (bar != score_bar and bar + 1 >= panel.n_bars):
                continue
            members = universe & panel.traded[bar]
            if members.sum() < MIN_CROSS_SECTION:
                continue
            raw_all = self._pending.get(bar)
            if raw_all is None:
                raw_all = raw_features(panel, bar, history)
            if bar == score_bar:
                raw = raw_all[members]
                idx = np.flatnonzero(members)
                rank = normalize(raw_all, members, bar)
                z = cross_sectional_z(raw).astype(np.float16).astype(np.float32)
                h = own_history_z(raw, self.previous.get(bar, deque()), idx).astype(np.float16).astype(np.float32)
                matrix = np.concatenate([rank, z, h], axis=1)
            if bar in SAMPLE_BARS and bar + 1 < panel.n_bars:
                self._pending[bar] = raw_all
        return matrix, members_t

    def __call__(self, panel: DayPanel, t: int, history: History) -> np.ndarray:
        score = np.full(panel.close.shape[1], np.nan)
        matrix, members = self.features(panel, t, history)
        if matrix is not None and members.sum() >= MIN_CROSS_SECTION:
            score[members] = self.model.predict(matrix)
        return score
