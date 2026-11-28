"""Build the training table: features at each decision time and forward returns after the fill."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

from snp500.data import BarStore
from snp500.features import normalize, raw_features, sequence_features
from snp500.history import History
from snp500.models import MIN_CROSS_SECTION

SAMPLE_BARS = tuple(range(30, 390, 30))
# Label name -> (days ahead, bars ahead). "eod" runs to the same day's last close.
HORIZONS = ("h30", "eod", "d1", "d5")
DAYS_AHEAD = {"d1": 1, "d5": 5}
# Sessions of history the longest feature needs (250-day momentum).
WARMUP_DAYS = 252
LABEL_CLIP = 4.0
# Matches TradingConfig.bars_before_close: where once-a-day strategies rebalance.
DAILY_DECISION_BARS_BEFORE_CLOSE = 30


def _demean_and_scale(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cross-sectional excess return, and the same in clipped standard deviations."""
    with np.errstate(invalid="ignore"):
        excess = returns - np.nanmean(returns)
        z = np.clip(excess / np.nanstd(returns), -LABEL_CLIP, LABEL_CLIP)
    return excess, z


def build_dataset(
    store: BarStore, start: dt.date, end: dt.date, out_dir: Path, universe_size: int = 300, sequences_at: str = "daily"
) -> None:
    """Write one file per year under `out_dir`. Days before `start` are read only to warm up history.

    Every forward return starts at the close of bar t+1, where the trade would fill. With
    `sequences_at="daily"` the 60-day history is stored only for the once-a-day decision rows; with
    "all" it is stored for every row.
    """
    assert sequences_at in ("daily", "all")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_dates = [d for d in store.dates(dt.date(1900, 1, 1), end)]
    first = max(next(i for i, d in enumerate(all_dates) if d >= start) - WARMUP_DAYS - 5, 0)
    n = len(store.symbols)

    history = History()
    days = []  # per emitted day: dict of arrays
    fills, ratios, day_dates = [], [], []  # per day, for the multi-day labels
    buffer: list[np.ndarray] = []  # histories of the year being read, in row order
    buffer_year = None

    def flush_sequences() -> None:
        if buffer:
            np.save(out_dir / f"{buffer_year}_sequences.npy", np.concatenate(buffer))
            buffer.clear()

    for panel in store.panels(all_dates[first], end):
        if panel.date.year != buffer_year:
            flush_sequences()
            buffer_year = panel.date.year
        history.start_day(panel)
        fill = np.full((len(SAMPLE_BARS), n), np.nan)
        emit = panel.date >= start and len(history) >= WARMUP_DAYS
        universe = history.universe(universe_size) if emit else None
        rows = []
        for s, t in enumerate(SAMPLE_BARS):
            if t + 1 >= panel.n_bars:
                continue
            fill[s] = panel.close[t + 1]
            if not emit or not universe.any():
                continue
            # Same rule as live trading: only names that printed in the decision bar.
            members = universe & panel.traded[t]
            if members.sum() < MIN_CROSS_SECTION:
                continue
            x = normalize(raw_features(panel, t, history), members, t)
            idx = np.flatnonzero(members)
            with np.errstate(invalid="ignore", divide="ignore"):
                h30 = panel.close[t + 31, idx] / fill[s, idx] - 1 if t + 31 < panel.n_bars else np.full(idx.size, np.nan)
                eod = panel.close[-1, idx] / fill[s, idx] - 1
            is_daily = t == panel.n_bars - DAILY_DECISION_BARS_BEFORE_CLOSE
            if is_daily or sequences_at == "all":
                buffer.append(sequence_features(panel, t, history, universe)[idx].astype(np.float16))
            rows.append((s, t, idx, x, h30, eod, is_daily))
        fills.append(fill)
        ratios.append(panel.split_ratio.copy())
        day_dates.append(panel.date)
        days.append(rows)
        history.end_day(panel)
    flush_sequences()

    # Multi-day labels: same sample slot k days later, brought back to the earlier day's share basis.
    year_parts: dict[int, list] = {}
    for i, rows in enumerate(days):
        for s, t, idx, x, h30, eod, is_daily in rows:
            returns = {"h30": h30, "eod": eod}
            for name, k in DAYS_AHEAD.items():
                if i + k < len(fills):
                    factor = np.prod(np.stack(ratios[i + 1 : i + k + 1]), axis=0)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        returns[name] = fills[i + k][s, idx] * factor[idx] / fills[i][s, idx] - 1
                else:
                    returns[name] = np.full(idx.size, np.nan)
            pairs = [_demean_and_scale(returns[name]) for name in HORIZONS]
            date = day_dates[i]
            year_parts.setdefault(date.year, []).append(
                (
                    x,
                    np.full(idx.size, date.year * 10000 + date.month * 100 + date.day, dtype=np.int32),
                    np.full(idx.size, t, dtype=np.int16),
                    idx.astype(np.int16),
                    np.column_stack([p[0] for p in pairs]).astype(np.float32),
                    np.column_stack([p[1] for p in pairs]).astype(np.float32),
                    np.full(idx.size, is_daily),
                )
            )
    for year, parts in sorted(year_parts.items()):
        x, date, bar, symbol, excess, z, daily = (np.concatenate(col) for col in zip(*parts))
        # The sequences file has one entry per row where `daily` is true, or one per row if `sequences_all`.
        np.savez(
            out_dir / f"{year}.npz", x=x, date=date, bar=bar, symbol=symbol, excess=excess, z=z, daily=daily,
            sequences_all=np.array(sequences_at == "all"),
        )
        print(f"{year}: {x.shape[0]:,} rows")


def load_dataset(data_dir: Path, years: list[int], sequences: bool | str = False) -> dict[str, np.ndarray]:
    """With `sequences=True`, only the once-a-day decision rows are returned, plus their daily history.
    With `sequences="all"`, every row is returned with its history (needs a dataset built with all)."""
    keys = ("x", "date", "bar", "symbol", "excess", "z")
    parts = [np.load(Path(data_dir) / f"{year}.npz") for year in years]
    if not sequences:
        return {key: np.concatenate([p[key] for p in parts]) for key in keys}
    every_row = sequences == "all"
    histories = []
    for year, p in zip(years, parts):
        stored_all = "sequences_all" in p.files and bool(p["sequences_all"])
        if every_row and not stored_all:
            raise ValueError(f"{year}: this dataset stores histories for the daily rows only")
        history = np.load(Path(data_dir) / f"{year}_sequences.npy")
        histories.append(history if every_row or not stored_all else history[p["daily"]])
    rows = [slice(None) if every_row else p["daily"] for p in parts]
    out = {key: np.concatenate([p[key][r] for p, r in zip(parts, rows)]) for key in keys}
    out["sequence"] = np.concatenate(histories)
    return out
