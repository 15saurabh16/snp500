"""Run the retuned and cross-combination LightGBM variants on 2025, for information only.

    uv run python scripts/variants_2025.py --dataset DIR --data-dir DIR --models DIR

Same protocol as the 2025 comparison: each model is refitted on the eight years before 2025 (2017-2024, rows up
to 20 December 2024; column 5 expands from 2010), with the settings fixed from the 2024 tuning. These variants
were not part of the pre-set comparison, so the results do not change the selection.
"""

from __future__ import annotations

from snp500.runtime import ensure_single_openmp

ensure_single_openmp()

import argparse
import csv
import datetime as dt
import json
from pathlib import Path

import numpy as np

from snp500.data import BarStore
from snp500.dataset import WARMUP_DAYS
from snp500.metrics import compute_metrics
from snp500.models import Gbdt
from snp500.sim import SimConfig, simulate_many
from beta_diagnostic import market_returns, regress
from tune_bn import CAPITAL, Trees, make_strategy
from window_tests import Data

# model: (first training year, leaves, minimum rows per leaf, trees)
MODELS = {"M1": (2017, 31, 2000, 15), "M2": (2017, 7, 500, 50), "M3": (2017, 63, 8000, 28), "M5": (2010, 7, 500, 15)}
T3 = (0.5, dict(mode="quantile", quantile=0.2, inverse_vol=False))
T6 = (1.0, dict(mode="quantile", quantile=0.05, inverse_vol=False, beta_neutral=True, beta_scale_limit=0.25))
COLUMNS = {
    "2. Dollar-neutral, Sharpe-retuned": ("M2", (1.0, dict(mode="quantile", quantile=0.1, inverse_vol=True))),
    "3. Dollar-neutral, MSE-retuned": ("M3", T3),
    "5. Beta-neutral, Sharpe-retuned": ("M5", (1.0, dict(mode="quantile", quantile=0.1, inverse_vol=True, beta_neutral=True, beta_scale_limit=0.25))),
    "6. Beta-neutral, MSE-retuned": ("M3", T6),
    "7. Dollar-neutral, original model + column 3's trading": ("M1", T3),
    "8. Beta-neutral, original model + column 6's trading": ("M1", T6),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    args = parser.parse_args()
    data = Data(args.dataset)
    store = BarStore(args.data_dir)
    fitted = {}
    for name, (first, leaves, min_data, trees) in MODELS.items():
        rows = data.span(first, 2024)
        keep = np.flatnonzero(np.isfinite(data.z[rows])) + rows.start
        fitted[name] = Trees(Gbdt(num_leaves=leaves, min_data_in_leaf=min_data).fit(data.x[keep], data.z[keep], rounds=trees), trees)
        print(f"fitted {name}: from {first}, {leaves} leaves, {min_data} rows, {trees} trees, {len(keep):,} rows", flush=True)
    strategies = {label: make_strategy(fitted[model], fraction, portfolio) for label, (model, (fraction, portfolio)) in COLUMNS.items()}
    start = dt.date(2025, 1, 1)
    results = simulate_many(store.panels(store.days_before(start, WARMUP_DAYS + 5), dt.date(2025, 12, 31)), strategies, SimConfig(), trade_from=start)

    market = market_returns(store, args.models / "market_returns_2025.csv", 2025, 2025)
    out, rows_csv = {}, []
    for label, result in results.items():
        m = compute_metrics(result, CAPITAL)
        dates = [d for d in result.dates if d in market]
        y = np.array([p for d, p in zip(result.dates, result.pnl) if d in market]) / CAPITAL
        beta = regress(y, np.array([market[d] for d in dates]))["beta"]
        out[label] = {"sharpe": m["sharpe_annualized"], "return_pct": 100 * m["return_on_capital"], "max_drawdown_pct": 100 * m["max_drawdown"] / CAPITAL,
                      "calmar": m["calmar"], "turnover": m["turnover_per_day"], "pnl": m["pnl"], "return_on_exposure_pct": 100 * m["return_on_exposure"], "beta": beta}
        rows_csv += [f"2025,{d},{label},{p:.2f}" for d, p in zip(result.dates, result.pnl)]
        print(f"{label:58} Sharpe {out[label]['sharpe']:.2f}  return {out[label]['return_pct']:.1f}%  drawdown {out[label]['max_drawdown_pct']:.1f}%  Calmar {out[label]['calmar']:.2f}  beta {beta:.2f}", flush=True)
    (args.models / "variants_2025.json").write_text(json.dumps(out, indent=2))
    (args.models / "variants_2025_daily_pnl.csv").write_text("year,date,strategy,pnl\n" + "\n".join(rows_csv) + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
