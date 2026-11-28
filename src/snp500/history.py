"""Rolling daily state a strategy carries from one day to the next."""

from __future__ import annotations

from collections import deque

import numpy as np

from snp500.data import DayPanel

PRICE_FIELDS = ("open", "high", "low", "close")
OTHER_FIELDS = ("dollar_volume", "intraday_vol", "first_30m_ret", "last_30m_ret")


def day_summary(panel: DayPanel, t: int | None = None) -> dict[str, np.ndarray]:
    """Per-symbol summary of a session, using bars 0..t (the whole day when t is None)."""
    end = panel.n_bars if t is None else t + 1
    close = panel.close[:end]
    with np.errstate(invalid="ignore", divide="ignore", all="ignore"):
        if panel.open is not None:
            opens = panel.open[:end]
            first = np.argmax(np.isfinite(opens), axis=0)
            open_ = np.take_along_axis(opens, first[None, :], axis=0)[0]
            open_ = np.where(np.isfinite(open_), open_, close[0])
            high = np.fmax(np.nanmax(np.where(np.isfinite(panel.high[:end]), panel.high[:end], -np.inf), axis=0), close[-1])
            low = np.fmin(np.nanmin(np.where(np.isfinite(panel.low[:end]), panel.low[:end], np.inf), axis=0), close[-1])
        else:
            open_, high, low = close[0], np.nanmax(close, axis=0), np.nanmin(close, axis=0)
        never_traded = ~np.isfinite(close[-1])
        high, low = np.where(never_traded, np.nan, high), np.where(never_traded, np.nan, low)
        dollars = np.nan_to_num(panel.vwap[:end]) * panel.volume[:end]
        return {
            "open": open_,
            "high": high,
            "low": low,
            "close": close[-1].copy(),
            "dollar_volume": dollars.sum(axis=0),
            "intraday_vol": np.nanstd(np.diff(np.log(close), axis=0), axis=0) if end > 5 else np.full(close.shape[1], np.nan),
            "first_30m_ret": close[min(30, end - 1)] / open_ - 1,
            "last_30m_ret": close[-1] / close[max(end - 31, 0)] - 1,
        }


class History:
    """Daily summaries for the last `window` sessions, known as of the prior close.

    Stored prices are kept on today's share basis: `start_day` rescales them on split dates using
    only that day's ratio, so nothing here depends on splits that have not happened yet.
    """

    def __init__(self, window: int = 260):
        self.days: deque[dict[str, np.ndarray]] = deque(maxlen=window)
        # Per-day scratch space for values derived from the history; cleared when a day is added.
        self.cache: dict = {}

    def start_day(self, panel: DayPanel) -> None:
        if (panel.split_ratio != 1.0).any():
            for day in self.days:
                for name in PRICE_FIELDS:
                    day[name] = day[name] / panel.split_ratio
            self.cache.clear()

    def end_day(self, panel: DayPanel) -> None:
        self.days.append(day_summary(panel))
        self.cache.clear()

    def __len__(self) -> int:
        return len(self.days)

    def series(self, name: str, days: int) -> np.ndarray:
        """The last `days` sessions of one field, oldest first, shape (days, n_symbols)."""
        key = ("series", name, days)
        if key not in self.cache:
            self.cache[key] = np.stack([day[name] for day in list(self.days)[-days:]])
        return self.cache[key]

    def close(self, days_ago: int = 1) -> np.ndarray:
        return self.days[-days_ago]["close"]

    def median_dollar_volume(self, days: int = 20) -> np.ndarray:
        return np.median(self.series("dollar_volume", min(days, len(self))), axis=0)

    def volatility(self, days: int = 20) -> np.ndarray:
        """Standard deviation of daily close-to-close returns."""
        closes = self.series("close", min(days + 1, len(self)))
        with np.errstate(invalid="ignore", divide="ignore", all="ignore"):
            return np.nanstd(closes[1:] / closes[:-1] - 1, axis=0)

    def universe(self, size: int, min_price: float = 5.0, min_days: int = 20) -> np.ndarray:
        """The `size` most liquid symbols by median dollar volume, as of the prior close."""
        key = ("universe", size, min_price, min_days)
        if key in self.cache:
            return self.cache[key]
        n = self.days[-1]["close"].shape[0] if self.days else 0
        if len(self) < min_days + 1:
            return np.zeros(n, dtype=bool)
        recent = self.series("close", min_days + 1)
        liquidity = self.median_dollar_volume(min_days)
        ok = np.isfinite(recent).all(axis=0) & (recent[-1] >= min_price) & (liquidity > 0)
        liquidity = np.where(ok, liquidity, -np.inf)
        chosen = np.zeros(n, dtype=bool)
        chosen[np.argsort(-liquidity)[:size]] = True
        self.cache[key] = chosen & ok
        return self.cache[key]
