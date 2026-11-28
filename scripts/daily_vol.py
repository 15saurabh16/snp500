"""Save each stock's trailing 20-day volatility for every trading day (the inverse-volatility weight's input).

    uv run python scripts/daily_vol.py --data-dir DIR --out FILE

Same value the portfolio uses at the 15:30 decision: History.volatility() after start_day, before the day ends.
Rows are days, columns are symbol indices; NaN where the stock has too little history.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np

from snp500.data import BarStore
from snp500.history import History

parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

store = BarStore(args.data_dir)
end = dt.date(2024, 12, 31)
first = next(iter(store.dates(dt.date(1900, 1, 1), end)))
history, dates, vols = History(), [], []
for panel in store.panels(first, end):
    history.start_day(panel)
    with np.errstate(invalid="ignore", divide="ignore"):
        vols.append(np.asarray(history.volatility(), dtype=np.float32) if len(history) > 20 else np.full(len(store.symbols), np.nan, dtype=np.float32))
    dates.append(panel.date.year * 10000 + panel.date.month * 100 + panel.date.day)
    history.end_day(panel)
    if len(dates) % 500 == 0:
        print(len(dates), panel.date, flush=True)
np.savez(args.out, date=np.array(dates, dtype=np.int32), vol=np.stack(vols))
print("done", len(dates), "days", flush=True)
