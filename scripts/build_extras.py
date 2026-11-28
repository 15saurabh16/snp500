"""Extra feature blocks for the magnitude and missingness tests, row-aligned with the existing dataset.

    uv run python scripts/build_extras.py --data-dir DIR --out-dir DIR [--start 2010-01-01 --end 2024-12-31]

Walks the same days, decision times and stocks as dataset.build_dataset (the same universe and the same rule for which
stocks count) and writes, for each year, date / bar / symbol (to check alignment) and three blocks over the 57 ranked features:
  xz    robust cross-sectional z-score of the raw value: signed log1p, minus the median over the stocks, divided by 1.4826 x MAD,
        clipped at +-3, missing = 0. Keeps how far a stock is from the pack, which a rank drops.
  xh    the stock's value relative to its own previous 60 sessions at the same decision time (mean and standard deviation of those
        sessions, at least 20 needed, today excluded), clipped at +-3, missing or too short = 0.
  miss  1 where the raw value is missing (the rank features set these to 0, the same as a median stock).
"""

from __future__ import annotations

import argparse
import datetime as dt
from collections import deque
from pathlib import Path

import numpy as np

from snp500.data import BarStore
from snp500.dataset import SAMPLE_BARS, WARMUP_DAYS
from snp500.features import raw_features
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--start", type=dt.date.fromisoformat, default=dt.date(2010, 1, 1))
    parser.add_argument("--end", type=dt.date.fromisoformat, default=dt.date(2024, 12, 31))
    parser.add_argument("--universe-size", type=int, default=300)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    store = BarStore(args.data_dir)
    all_dates = store.dates(dt.date(1900, 1, 1), args.end)
    first = max(next(i for i, d in enumerate(all_dates) if d >= args.start) - WARMUP_DAYS - 5, 0)
    history = History()
    previous = [deque(maxlen=HISTORY_DAYS) for _ in SAMPLE_BARS]
    year_rows: dict[int, list] = {}
    for panel in store.panels(all_dates[first], args.end):
        history.start_day(panel)
        emit = panel.date >= args.start and len(history) >= WARMUP_DAYS
        universe = history.universe(args.universe_size) if emit else None
        today = []
        for s, t in enumerate(SAMPLE_BARS):
            if t + 1 >= panel.n_bars or not emit or not universe.any():
                continue
            members = universe & panel.traded[t]
            if members.sum() < MIN_CROSS_SECTION:
                continue
            raw_all = raw_features(panel, t, history)
            raw = raw_all[members]
            idx = np.flatnonzero(members)
            xz = cross_sectional_z(raw)
            xh = own_history_z(raw, previous[s], idx)
            rows = (np.full(idx.size, panel.date.year * 10000 + panel.date.month * 100 + panel.date.day, dtype=np.int32), np.full(idx.size, t, dtype=np.int16),
                    idx.astype(np.int16), xz.astype(np.float16), xh.astype(np.float16), ~np.isfinite(raw))
            year_rows.setdefault(panel.date.year, []).append(rows)
            today.append((s, raw_all[:, :]))
        for s, raw_all in today:
            previous[s].append(raw_all)
        history.end_day(panel)
    for year, parts in sorted(year_rows.items()):
        date, bar, symbol, xz, xh, miss = (np.concatenate(col) for col in zip(*parts))
        np.savez(args.out_dir / f"{year}.npz", date=date, bar=bar, symbol=symbol, xz=xz, xh=xh, miss=miss)
        print(f"{year}: {len(date):,} rows", flush=True)


if __name__ == "__main__":
    main()
