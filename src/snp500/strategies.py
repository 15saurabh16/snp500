"""Sanity-check strategies used to validate the simulator and metrics."""

from __future__ import annotations

import numpy as np

from snp500.data import DayPanel


def _active(panel: DayPanel) -> np.ndarray:
    """Symbols that have a price and printed at least once today, judged bar by bar."""
    return ~np.isnan(panel.close) & (np.cumsum(panel.traded, axis=0) > 0)


class DoNothing:
    def targets(self, panel: DayPanel) -> np.ndarray:
        return np.zeros_like(panel.close)


class BuyAndHold:
    """Equal dollars in every symbol, sized once per holding period and then left alone."""

    def __init__(self, capital: float):
        self.capital = capital
        self._shares: np.ndarray | None = None
        self._month: tuple[int, int] | None = None

    def targets(self, panel: DayPanel) -> np.ndarray:
        month = (panel.date.year, panel.date.month)
        if self._shares is None or month != self._month:
            first = panel.close[0]
            ok = ~np.isnan(first) & panel.traded[0]
            self._shares = np.where(ok, self.capital / max(ok.sum(), 1) / np.where(ok, first, 1.0), 0.0)
            self._month = month
        else:
            self._shares = self._shares * panel.split_ratio
        return np.tile(self._shares, (panel.n_bars, 1))


class RandomLongShort:
    """Dollar-neutral random book, redrawn every `hold_bars`. Expected P&L is minus the costs."""

    def __init__(self, capital: float, hold_bars: int = 30, seed: int = 0):
        self.capital = capital
        self.hold_bars = hold_bars
        self.rng = np.random.default_rng(seed)

    def targets(self, panel: DayPanel) -> np.ndarray:
        out = np.zeros_like(panel.close)
        active = _active(panel)
        for t in range(0, panel.n_bars, self.hold_bars):
            ok = active[t]
            if ok.sum() < 2:
                continue
            side = self.rng.permutation(np.where(np.arange(ok.sum()) % 2 == 0, 1.0, -1.0))
            shares = np.zeros(panel.close.shape[1])
            shares[ok] = side * self.capital / ok.sum() / panel.close[t, ok]
            out[t : t + self.hold_bars] = shares
        return out


class Oracle:
    """Cheats by looking `horizon` bars ahead of the fill. Only for checking sign and alignment:
    a correct simulator must show a large profit here."""

    def __init__(self, capital: float, horizon: int = 30):
        self.capital = capital
        self.horizon = horizon

    def targets(self, panel: DayPanel) -> np.ndarray:
        close = panel.close
        out = np.zeros_like(close)
        active = _active(panel)
        for t in range(0, panel.n_bars - self.horizon - 1, self.horizon):
            ok = active[t]
            if ok.sum() < 2:
                continue
            future = close[t + 1 + self.horizon, ok] / close[t + 1, ok] - 1
            side = np.sign(future - np.median(future))
            shares = np.zeros(close.shape[1])
            shares[ok] = side * self.capital / ok.sum() / close[t, ok]
            out[t : t + self.horizon] = shares
        return out


def check_causality(strategy_factory, panel: DayPanel, bars: list[int]) -> None:
    """Raise if the targets at or before bar t change when the bars after t are replaced."""
    full = np.asarray(strategy_factory().targets(panel))
    for t in bars:
        changed = np.asarray(strategy_factory().targets(panel.scrambled_after(t, seed=t)))
        if not np.allclose(full[: t + 1], changed[: t + 1], equal_nan=True):
            raise AssertionError(f"targets at or before bar {t} depend on later bars")


REGISTRY = {
    "do_nothing": lambda capital: DoNothing(),
    "buy_and_hold": lambda capital: BuyAndHold(capital),
    "random": lambda capital: RandomLongShort(capital),
    "oracle": lambda capital: Oracle(capital),
}
