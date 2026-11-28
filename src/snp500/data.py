"""Dense per-day panels of minute bars, read from the ingested layout."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import polars as pl

from snp500.ingest import HOLDOUT_START

# A price older than this many sessions is dropped, so a ticker that stops trading (and may later be
# reused by another company) does not carry its old price forward indefinitely.
MAX_STALE_SESSIONS = 5

FIELDS = ("open", "high", "low", "close", "vwap", "volume", "trade_count")


@dataclass
class DayPanel:
    """One trading day on a dense (minute, symbol) grid.

    `close` is forward-filled within the day, seeded with the previous session's split-adjusted
    close, so it is the last known price at every bar. It is NaN until a symbol has ever traded.
    `traded` marks bars that actually printed. `split_ratio` is the share multiplier that takes
    effect before the first bar (1.0 on almost every day).
    """

    date: dt.date
    symbols: list[str]
    close: np.ndarray
    traded: np.ndarray
    split_ratio: np.ndarray
    open: np.ndarray | None = None
    high: np.ndarray | None = None
    low: np.ndarray | None = None
    vwap: np.ndarray | None = None
    volume: np.ndarray | None = None
    trade_count: np.ndarray | None = None
    # Set by the simulator: positions are forced flat at this day's last close.
    is_period_end: bool = False

    @property
    def n_bars(self) -> int:
        return self.close.shape[0]

    def scrambled_after(self, t: int, seed: int = 0) -> DayPanel:
        """A copy whose bars after `t` are replaced with different data; bars 0..t are untouched."""
        rng = np.random.default_rng(seed)
        fields = {}
        for name in ("close", "traded", *FIELDS):
            values = getattr(self, name)
            if values is None:
                continue
            values = values.copy()
            later = values[t + 1:]
            if name == "traded":
                values[t + 1:] = rng.random(later.shape) > 0.3
            else:
                values[t + 1:] = later * rng.uniform(0.8, 1.25, later.shape)
            fields[name] = values
        return DayPanel(
            date=self.date, symbols=self.symbols, split_ratio=self.split_ratio, is_period_end=self.is_period_end, **fields
        )


def _ffill_rows(values: np.ndarray, seed: np.ndarray) -> np.ndarray:
    stacked = np.vstack([seed[None, :], values])
    idx = np.where(~np.isnan(stacked), np.arange(stacked.shape[0])[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    return np.take_along_axis(stacked, idx, axis=0)[1:]


class BarStore:
    def __init__(self, root: Path | str, allow_holdout: bool = False):
        self.root = Path(root)
        self.allow_holdout = allow_holdout
        dirs = [self.root / "bars"] + ([self.root / "holdout" / "bars"] if allow_holdout else [])
        self._files = {
            dt.date.fromisoformat(p.stem.removeprefix("date=")): p for d in dirs for p in d.glob("date=*.parquet")
        }
        split_files = [self.root / "splits.parquet"] + (
            [self.root / "holdout" / "splits.parquet"] if allow_holdout else []
        )
        frames = [pl.read_parquet(p) for p in split_files if p.exists()]
        splits = pl.concat(frames) if frames else pl.DataFrame(schema={"symbol": pl.String, "date": pl.Date, "ratio": pl.Float64})
        self._splits = {(s, d): r for s, d, r in splits.iter_rows()}
        symbols = set()
        for p in self._files.values():
            symbols.update(pl.scan_parquet(p).select(pl.col("symbol").unique()).collect()["symbol"])
        self.symbols = sorted(symbols)

    def dates(self, start: dt.date, end: dt.date) -> list[dt.date]:
        if not self.allow_holdout and end >= HOLDOUT_START:
            raise PermissionError(
                f"{end} is in the holdout period (from {HOLDOUT_START}); open the store with allow_holdout=True"
            )
        return sorted(d for d in self._files if start <= d <= end)

    def days_before(self, date: dt.date, count: int) -> dt.date:
        """The trading day `count` sessions before `date` (or the earliest available)."""
        earlier = sorted(d for d in self._files if d < date)
        return earlier[-count] if len(earlier) >= count else (earlier[0] if earlier else date)

    def panels(self, start: dt.date, end: dt.date) -> Iterator[DayPanel]:
        """Yield consecutive day panels, all on the same symbol axis (`self.symbols`)."""
        n = len(self.symbols)
        col = {s: i for i, s in enumerate(self.symbols)}
        last_close = np.full(n, np.nan)
        sessions_without_trade = np.zeros(n, dtype=int)
        for date in self.dates(start, end):
            bars = pl.read_parquet(self._files[date])
            # Early-close days still carry a few stray prints after the bell. The session ends at
            # the last minute in which a normal share of symbols traded.
            active = np.bincount(bars["minute"].to_numpy().astype(np.int64))
            n_bars = int(np.flatnonzero(active > 0.5 * active.max())[-1]) + 1
            bars = bars.filter(pl.col("minute") < n_bars)
            rows = bars["minute"].to_numpy().astype(np.int64)
            cols = bars["symbol"].replace_strict(col, return_dtype=pl.Int64).to_numpy()
            dense = {}
            for f in FIELDS:
                fill = 0.0 if f in ("volume", "trade_count") else np.nan
                arr = np.full((n_bars, n), fill)
                arr[rows, cols] = bars[f].to_numpy()
                dense[f] = arr
            traded = np.zeros((n_bars, n), dtype=bool)
            traded[rows, cols] = True

            ratio = np.ones(n)
            for (sym, d), r in self._splits.items():
                if d == date:
                    ratio[col[sym]] = r
            close = _ffill_rows(dense.pop("close"), last_close / ratio)
            sessions_without_trade = np.where(traded.any(axis=0), 0, sessions_without_trade + 1)
            last_close = np.where(sessions_without_trade >= MAX_STALE_SESSIONS, np.nan, close[-1])
            yield DayPanel(date=date, symbols=self.symbols, close=close, traded=traded, split_ratio=ratio, **dense)
