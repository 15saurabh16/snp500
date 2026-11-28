"""Walk-forward check for a transformer trained on all 12 decision times a day.

For each test year, refit the network on the eight years before it (rows up to 20 December of the
year before, so 5-day labels do not reach into the test year), for the epoch count found on the
tuning year and with no early stopping, then trade the test year. Results are written after every
year, so a partial run is usable.

    uv run python scripts/walk_forward_all_times.py --dataset DIR --data-dir DIR --models DIR \
        --years 2018 2019 2020 2021 2022 2023 [--variant transformer_all] [--smoke]

`--smoke` skips training and uses the saved model, to test the trading and output code quickly.
Years already in the results files are skipped, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

from snp500.runtime import ensure_single_openmp

ensure_single_openmp()

import argparse
import datetime as dt
import json
import os
from pathlib import Path

from snp500.baselines import ScoreStrategy, TradingConfig
from snp500.data import BarStore
from snp500.dataset import WARMUP_DAYS
from snp500.deep import DeepModel, GroupStore
from snp500.metrics import compute_metrics
from snp500.models import ModelSignal
from snp500.portfolio import PortfolioConfig
from snp500.sim import SimConfig, simulate_many

CAPITAL = 10_000_000


def write_atomic(path: Path, text: str) -> None:
    """Write through a temporary file, so a crash or power loss never leaves a half-written result."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    os.replace(temporary, path)
WINDOW_YEARS = 8
SETTINGS = {"daily_half_quantile": dict(mode="quantile", quantile=0.1), "daily_half_rank": dict(mode="rank")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--years", type=int, nargs="+", required=True)
    parser.add_argument("--variant", default="transformer_all")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    tuned = DeepModel.load(args.models / f"{args.variant}.pt")
    stem = f"wf_{args.variant}" + ("_smoke" if args.smoke else "")
    store = BarStore(args.data_dir)
    table, daily_rows = {}, []
    results_file, pnl_file = args.models / f"{stem}.json", args.models / f"{stem}_daily_pnl.csv"
    if results_file.exists() and pnl_file.exists():
        table = json.loads(results_file.read_text())
        daily_rows = pnl_file.read_text().splitlines()[1:]
    finished = {y for y in map(str, args.years) if table and all(y in per_year for per_year in table.values())
                and any(row.startswith(f"{y},") for row in daily_rows)}
    for year in args.years:
        if str(year) in finished:
            print(f"{year}: already done, skipping", flush=True)
            continue
        daily_rows = [row for row in daily_rows if not row.startswith(f"{year},")]
        if args.smoke:
            model = tuned
        else:
            train = GroupStore(args.dataset, list(range(year - WINDOW_YEARS, year)), last_date=(year - 1) * 10000 + 1220)
            print(f"{year}: training on {len(train):,} cross-sections for {tuned.best_epoch} epochs x {tuned.config.seeds} seeds", flush=True)
            model = DeepModel(tuned.config).fit(train, None, fixed_epochs=tuned.best_epoch, verbose=True)
            del train
        strategies = {}
        for label, portfolio in SETTINGS.items():
            config = TradingConfig(capital=CAPITAL, portfolio=PortfolioConfig(**portfolio), rebalance_every=None,
                                   flat_overnight=False, trade_fraction=0.5)
            strategies[f"{args.variant}/{label}"] = ScoreStrategy(ModelSignal(model), config)
        start = dt.date(year, 1, 1)
        results = simulate_many(
            store.panels(store.days_before(start, WARMUP_DAYS + 5), dt.date(year, 12, 31)), strategies, SimConfig(), trade_from=start
        )
        for name, result in results.items():
            daily_rows += [f"{year},{d},{name},{v:.2f}" for d, v in zip(result.dates, result.pnl)]
            m = compute_metrics(result, CAPITAL)
            table.setdefault(name, {})[str(year)] = {"sharpe": m["sharpe_annualized"], "return_pct": 100 * m["return_on_capital"],
                                                      "max_drawdown_pct": 100 * m["max_drawdown"] / CAPITAL, "turnover": m["turnover_per_day"]}
            print(f"{year} {name}: Sharpe {m['sharpe_annualized']:.2f}, return {100 * m['return_on_capital']:.1f}%", flush=True)
        write_atomic(results_file, json.dumps(table, indent=2))
        write_atomic(pnl_file, "year,date,strategy,pnl\n" + "\n".join(daily_rows) + "\n")
        if not args.smoke:
            import torch

            del model
            torch.mps.empty_cache()
    print("done", flush=True)


if __name__ == "__main__":
    main()
