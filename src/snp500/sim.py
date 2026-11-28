"""Backtest simulator shared by every strategy.

Timing: a target chosen with information through the close of bar t is filled at the close of
bar t+1. The last target of a day fills at the close of the next session's first bar.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Iterable, Protocol

import numpy as np

from snp500.data import DayPanel


class Strategy(Protocol):
    def targets(self, panel: DayPanel) -> np.ndarray:
        """Target shares, shape (n_bars, n_symbols). Row t may use only bars 0..t of `panel`
        (plus anything remembered from earlier days)."""
        ...


@dataclass
class SimConfig:
    cost_bps: float = 1.0
    # "month", "week", or an integer N meaning every N trading days.
    flatten_every: str | int = "month"


@dataclass
class SimResult:
    dates: list[dt.date] = field(default_factory=list)
    pnl: list[float] = field(default_factory=list)  # net of costs
    costs: list[float] = field(default_factory=list)
    traded_notional: list[float] = field(default_factory=list)
    gross_exposure: list[float] = field(default_factory=list)  # bar-average of sum |position * price|
    end_gross_exposure: list[float] = field(default_factory=list)


def is_period_end(date: dt.date, next_date: dt.date | None, day_index: int, flatten_every: str | int) -> bool:
    if next_date is None:
        return True
    if flatten_every == "month":
        return (date.year, date.month) != (next_date.year, next_date.month)
    if flatten_every == "week":
        return date.isocalendar()[:2] != next_date.isocalendar()[:2]
    return (day_index + 1) % int(flatten_every) == 0


class _Book:
    """Positions and P&L of one strategy as the days are fed in."""

    def __init__(self, strategy: Strategy, config: SimConfig):
        self.strategy = strategy
        self.cost_rate = config.cost_bps * 1e-4
        self.result = SimResult()
        self.position = self.pending = self.prev_close = None

    def warm_up(self, panel: DayPanel) -> None:
        self.strategy.targets(panel)

    def step(self, panel: DayPanel) -> None:
        close = panel.close
        n_bars, n = close.shape
        if self.position is None:
            self.position, self.pending, self.prev_close = np.zeros(n), np.zeros(n), close[0].copy()

        # A split changes the share count and the price together; value is unchanged.
        position = self.position * panel.split_ratio
        pending = self.pending * panel.split_ratio
        prev_close = self.prev_close / panel.split_ratio

        target = np.asarray(self.strategy.targets(panel), dtype=float)
        if target.shape != close.shape:
            raise ValueError(f"{panel.date}: targets shape {target.shape}, expected {close.shape}")
        target = np.where(~np.isnan(close), np.nan_to_num(target), 0.0)
        if panel.is_period_end:
            # The target at bar n_bars-2 fills at the last close, so the day ends flat.
            target[max(n_bars - 2, 0):] = 0.0

        # A held name whose price has gone missing (it stopped trading) is valued, and sold, at its
        # last known price instead of at zero.
        price = np.nan_to_num(np.where(np.isnan(close), prev_close[None, :], close))
        # held[t] is the position after the fill at the close of bar t.
        held = np.vstack([pending[None, :], target[:-1]])
        held_before = np.vstack([position[None, :], held[:-1]])
        price_before = np.vstack([np.nan_to_num(prev_close)[None, :], price[:-1]])

        gross_pnl = (held_before * (price - price_before)).sum()
        notional = (np.abs(held - held_before) * price).sum()
        cost = self.cost_rate * notional
        exposure = np.abs(held * price).sum(axis=1)

        r = self.result
        r.dates.append(panel.date)
        r.pnl.append(float(gross_pnl - cost))
        r.costs.append(float(cost))
        r.traded_notional.append(float(notional))
        r.gross_exposure.append(float(exposure.mean()))
        r.end_gross_exposure.append(float(exposure[-1]))
        self.position, self.pending = held[-1], target[-1]
        self.prev_close = np.where(np.isnan(close[-1]), prev_close, close[-1])


def simulate_many(
    panels: Iterable[DayPanel],
    strategies: dict[str, Strategy],
    config: SimConfig = SimConfig(),
    trade_from: dt.date | None = None,
) -> dict[str, SimResult]:
    """Backtest several strategies in a single pass over the data.

    Days before `trade_from` are shown to the strategies so they can build history, but nothing
    is traded or recorded.
    """
    books = {name: _Book(strategy, config) for name, strategy in strategies.items()}
    panels = iter(panels)
    panel = next(panels, None)
    day_index = 0
    while panel is not None:
        nxt = next(panels, None)
        if trade_from is not None and panel.date < trade_from:
            panel.is_period_end = True
            for book in books.values():
                book.warm_up(panel)
            panel = nxt
            continue
        panel.is_period_end = is_period_end(panel.date, nxt.date if nxt else None, day_index, config.flatten_every)
        for book in books.values():
            book.step(panel)
        panel = nxt
        day_index += 1
    return {name: book.result for name, book in books.items()}


def simulate(panels: Iterable[DayPanel], strategy: Strategy, config: SimConfig = SimConfig()) -> SimResult:
    return simulate_many(panels, {"strategy": strategy}, config)["strategy"]
