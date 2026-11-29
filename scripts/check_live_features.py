"""Check that the live feature code (ExtendedModelSignal) reproduces the training-table rows exactly.

    uv run python scripts/check_live_features.py --data-dir INGESTED --dataset DATASET_DIR --extras EXTRAS_DIR --year 2025 \
        --dates 2025-07-02 2025-07-03 2025-11-28

For each date the live signal is run through the preceding sessions (as the simulator does during warm-up) and its model input at
the once-a-day decision bar (30 bars before the close; on early closes the nearest training time at or before it) is compared with the stored row: 61 standard ranks, the z block and the h block.
Pass half-days (early closes) to check that case. Exits non-zero if any value differs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np

from snp500.data import BarStore
from snp500.dataset import SAMPLE_BARS
from snp500.extras import ExtendedModelSignal
from snp500.history import History


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--extras", type=Path, required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--dates", type=dt.date.fromisoformat, nargs="+", required=True)
    args = parser.parse_args()
    dates = sorted(args.dates)
    d, e = np.load(args.dataset / f"{args.year}.npz"), np.load(args.extras / f"{args.year}.npz")
    table = np.concatenate([d["x"], e["xz"].astype(np.float32), e["xh"].astype(np.float32)], axis=1)
    store = BarStore(args.data_dir)
    signal, history, bad = ExtendedModelSignal(model=None), History(), 0
    for panel in store.panels(store.days_before(dates[0], ExtendedModelSignal.warmup_days), dates[-1]):
        history.start_day(panel)
        t = panel.n_bars - 30
        matrix, members = signal.features(panel, t, history)
        bar = max([b for b in SAMPLE_BARS if b <= t], default=t)
        if panel.date in dates:
            key = panel.date.year * 10000 + panel.date.month * 100 + panel.date.day
            rows = (d["date"] == key) & (d["bar"] == bar)
            stored, symbols = table[rows], d["symbol"][rows].astype(int)
            live_symbols = np.flatnonzero(members)
            same_stocks = np.array_equal(symbols, live_symbols)
            diff = np.abs(matrix - stored).max() if same_stocks and matrix is not None else float("nan")
            ok = same_stocks and diff == 0.0
            bad += not ok
            print(f"{panel.date}  bars {panel.n_bars:3d}{' (half day)' if panel.n_bars < 390 else ''}  decision bar {t} (features of bar {bar})  stocks {len(live_symbols)} vs {len(symbols)}  "
                  f"same stocks {same_stocks}  max abs difference {diff:.3g}  {'OK' if ok else 'MISMATCH'}")
        history.end_day(panel)
    print("all matched" if not bad else f"{bad} date(s) differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
