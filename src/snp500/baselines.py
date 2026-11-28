"""Rule-based signals and the wrapper that trades any score through the shared portfolio layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from snp500.data import DayPanel
from snp500.features import daily_features
from snp500.history import History
from snp500.portfolio import PortfolioConfig, dollar_neutral_weights

# A signal returns one score per symbol at bar t, using bars 0..t and the history. Higher = long.
Signal = Callable[[DayPanel, int, History], np.ndarray]


def intraday_return(lookback: int, sign: float) -> Signal:
    """sign=-1 is reversal (buy recent losers), sign=+1 is momentum."""

    def signal(panel: DayPanel, t: int, history: History) -> np.ndarray:
        return sign * (panel.close[t] / panel.close[t - lookback] - 1)

    return signal


def since_prior_close(sign: float) -> Signal:
    """Return from the previous session's close to now. Early in the day this is the opening gap."""

    def signal(panel: DayPanel, t: int, history: History) -> np.ndarray:
        return sign * (panel.close[t] / history.close(1) - 1)

    return signal


def daily_return(days: int, sign: float) -> Signal:
    """Return over the last `days` sessions, measured to the current bar."""

    def signal(panel: DayPanel, t: int, history: History) -> np.ndarray:
        return sign * (panel.close[t] / history.close(days) - 1)

    return signal


def vwap_deviation(sign: float) -> Signal:
    """Price relative to the day's volume-weighted average price so far."""

    def signal(panel: DayPanel, t: int, history: History) -> np.ndarray:
        volume = panel.volume[: t + 1]
        dollars = np.nansum(panel.vwap[: t + 1] * volume, axis=0)
        shares = volume.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return sign * (panel.close[t] / (dollars / shares) - 1)

    return signal


@dataclass
class TradingConfig:
    capital: float
    gross_leverage: float = 1.0
    universe_size: int = 300
    # Rebalance every N bars starting at `first_bar`; None means once a day, `bars_before_close` from the end.
    rebalance_every: int | None = 30
    first_bar: int = 30
    bars_before_close: int = 30
    flat_overnight: bool = True
    # Fraction of the gap to the new book traded at each rebalance. Below 1 trades less and reacts slower.
    trade_fraction: float = 1.0
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)


class ScoreStrategy:
    def __init__(self, signal: Signal, config: TradingConfig):
        self.signal = signal
        self.config = config
        self.history = History()
        self._shares: np.ndarray | None = None
        self.on_weights: Callable[[object, np.ndarray], None] | None = None

    def _rebalance_bars(self, n_bars: int) -> set[int]:
        c = self.config
        if c.rebalance_every is None:
            return {max(n_bars - c.bars_before_close, 0)}
        # Stop early enough that the last rebalance has time to fill before the close.
        return set(range(c.first_bar, n_bars - 2, c.rebalance_every))

    def targets(self, panel: DayPanel) -> np.ndarray:
        c = self.config
        n_bars, n = panel.close.shape
        self.history.start_day(panel)
        shares = np.zeros(n) if self._shares is None else self._shares * panel.split_ratio
        universe = self.history.universe(c.universe_size)
        vol = self.history.volatility() if universe.any() else None
        beta = daily_features(self.history)["beta_60d"] if universe.any() and c.portfolio.beta_neutral else None
        rebalance = self._rebalance_bars(n_bars) if universe.any() else set()

        out = np.zeros((n_bars, n))
        for t in range(n_bars):
            if t in rebalance:
                with np.errstate(invalid="ignore", divide="ignore"):
                    score = self.signal(panel, t, self.history)
                # Only names that printed in this bar, so the signal is not built on a stale price.
                weights = dollar_neutral_weights(score, universe & panel.traded[t], c.portfolio, vol, beta)
                if weights is not None:
                    if self.on_weights is not None:
                        self.on_weights(panel.date, weights)
                    wanted = weights * c.capital * c.gross_leverage / np.where(weights != 0, panel.close[t], 1.0)
                    shares = shares + c.trade_fraction * (wanted - shares)
            out[t] = shares
        if c.flat_overnight or panel.is_period_end:
            out[max(n_bars - 2, 0):] = 0.0
        self._shares = out[-1].copy()
        self.history.end_day(panel)
        return out


def _baseline(signal: Signal, **trading) -> Callable[[float], ScoreStrategy]:
    return lambda capital: ScoreStrategy(signal, TradingConfig(capital=capital, **trading))


DAILY = dict(rebalance_every=None, flat_overnight=False)

BASELINES = {
    "intraday_reversal_5": _baseline(intraday_return(5, -1), rebalance_every=5, first_bar=5),
    "intraday_reversal_30": _baseline(intraday_return(30, -1), rebalance_every=30),
    "intraday_reversal_120": _baseline(intraday_return(120, -1), rebalance_every=120, first_bar=120),
    "intraday_momentum_30": _baseline(intraday_return(30, +1), rebalance_every=30),
    "vwap_reversal_30": _baseline(vwap_deviation(-1), rebalance_every=30),
    # One trade at 10:00 held to the close: fade (or follow) the move since yesterday's close.
    "gap_fade": _baseline(since_prior_close(-1), rebalance_every=10_000, first_bar=30),
    "gap_follow": _baseline(since_prior_close(+1), rebalance_every=10_000, first_bar=30),
    # Rebalanced once a day at 15:30 and held overnight.
    "daily_reversal_1": _baseline(daily_return(1, -1), **DAILY),
    "daily_reversal_5": _baseline(daily_return(5, -1), **DAILY),
    "daily_momentum_20": _baseline(daily_return(20, +1), **DAILY),
}
