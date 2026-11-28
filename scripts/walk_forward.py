"""Check tuned settings on earlier years the tuning never saw.

For each test year, refit the 1-day models on the eight years before it (fixed tree count and
epoch count, no early stopping) and trade that year with the settings chosen on the tuning year.
`--deep` adds the neural models named, plus a blend of each with the GBDT.

    uv run python scripts/walk_forward.py --dataset DIR --data-dir DIR --models DIR --years 2018 ... 2023
"""

from __future__ import annotations

from snp500.runtime import ensure_single_openmp

ensure_single_openmp()

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np

from snp500.baselines import BASELINES, ScoreStrategy, TradingConfig
from snp500.data import BarStore
from snp500.dataset import HORIZONS, WARMUP_DAYS, load_dataset
from snp500.metrics import compute_metrics
from snp500.models import Blend, Gbdt, ModelSignal, Ridge, load_model
from snp500.portfolio import PortfolioConfig
from snp500.sim import SimConfig, simulate_many
from snp500.strategies import REGISTRY

CAPITAL = 10_000_000
WINDOW_YEARS = 8
SETTINGS = {
    "daily_half_quantile": (dict(rebalance_every=None, flat_overnight=False, trade_fraction=0.5), dict(mode="quantile", quantile=0.1)),
    "daily_half_rank": (dict(rebalance_every=None, flat_overnight=False, trade_fraction=0.5), dict(mode="rank")),
    "every30_tenth_rank": (dict(rebalance_every=30, flat_overnight=False, trade_fraction=0.1), dict(mode="rank")),
    "daily_half_quantile_bn": (dict(rebalance_every=None, flat_overnight=False, trade_fraction=0.5), dict(mode="quantile", quantile=0.1, beta_neutral=True)),
    "daily_half_rank_bn": (dict(rebalance_every=None, flat_overnight=False, trade_fraction=0.5), dict(mode="rank", beta_neutral=True)),
    "trading_of_column_3": (dict(rebalance_every=None, flat_overnight=False, trade_fraction=0.5), dict(mode="quantile", quantile=0.2, inverse_vol=False)),
    "trading_of_column_6": (dict(rebalance_every=None, flat_overnight=False, trade_fraction=1.0), dict(mode="quantile", quantile=0.05, inverse_vol=False, beta_neutral=True, beta_scale_limit=0.25)),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--years", type=int, nargs="+", required=True)
    parser.add_argument("--deep", nargs="*", default=[], help="neural model files in --models to refit, e.g. mlp gru")
    parser.add_argument("--out", default="walk_forward.json")
    parser.add_argument("--settings", nargs="*", default=None, help="only these trading settings, e.g. daily_half_quantile daily_half_quantile_bn")
    parser.add_argument("--no-baselines", action="store_true", help="leave out the 5-day reversal rule and buy and hold")
    args = parser.parse_args()

    rounds = load_model(args.models / "gbdt_d1_from2016.txt").booster.num_trees()
    h = HORIZONS.index("d1")
    store = BarStore(args.data_dir)
    table = {}
    daily_rows = []
    for year in args.years:
        train = load_dataset(args.dataset, list(range(year - WINDOW_YEARS, year)))
        # Drop the last days, whose 1-day labels reach into the test year.
        ok = np.isfinite(train["z"][:, h]) & (train["date"] <= (year - 1) * 10000 + 1220)
        x, y = train["x"][ok], train["z"][ok, h].astype(np.float64)
        models = {"gbdt": Gbdt().fit(x, y, rounds=rounds), "ridge": Ridge(0.1).fit(x, y)}
        if args.deep:
            from snp500.deep import DeepModel, to_groups

            daily = load_dataset(args.dataset, list(range(year - WINDOW_YEARS, year)), sequences=True)
            keep = daily["date"] <= (year - 1) * 10000 + 1220
            groups = to_groups({k: v[keep] for k, v in daily.items()}, True)
            for name in args.deep:
                tuned = DeepModel.load(args.models / f"{name}.pt")
                models[name] = DeepModel(tuned.config).fit(groups, fixed_epochs=tuned.best_epoch)
                models[f"gbdt+{name}"] = Blend([models["gbdt"], models[name]])
        strategies = {} if args.no_baselines else {"daily_reversal_5": BASELINES["daily_reversal_5"](CAPITAL), "buy_and_hold": REGISTRY["buy_and_hold"](CAPITAL)}
        for kind, model in models.items():
            for label, (trading, portfolio) in SETTINGS.items():
                if args.settings and label not in args.settings:
                    continue
                config = TradingConfig(capital=CAPITAL, portfolio=PortfolioConfig(**portfolio), **trading)
                strategies[f"{kind}/{label}"] = ScoreStrategy(ModelSignal(model), config)
        start = dt.date(year, 1, 1)
        results = simulate_many(
            store.panels(store.days_before(start, WARMUP_DAYS + 5), dt.date(year, 12, 31)), strategies, SimConfig(), trade_from=start
        )
        for name, result in results.items():
            daily_rows += [f"{year},{d},{name},{v:.2f}" for d, v in zip(result.dates, result.pnl)]
            m = compute_metrics(result, CAPITAL)
            table.setdefault(name, {})[year] = {"sharpe": m["sharpe_annualized"], "return_pct": 100 * m["return_on_capital"],
                                                "max_drawdown_pct": 100 * m["max_drawdown"] / CAPITAL, "turnover": m["turnover_per_day"],
                                                "pnl": m["pnl"], "costs": m["costs"], "calmar": m["calmar"], "avg_gross_exposure": m["avg_gross_exposure"],
                                                "return_on_exposure_pct": 100 * m["return_on_exposure"], "days": m["days"]}
        print(f"done {year}", flush=True)

    (args.models / args.out).write_text(json.dumps(table, indent=2))
    (args.models / (Path(args.out).stem + "_daily_pnl.csv")).write_text("year,date,strategy,pnl\n" + "\n".join(daily_rows) + "\n")
    width = max(len(n) for n in table)
    for title, key, fmt in (("annualized Sharpe after costs", "sharpe", ".2f"), ("return on capital after costs (%)", "return_pct", ".1f"),
                            ("max drawdown (% of capital)", "max_drawdown_pct", ".1f")):
        print(f"\n{title}\n{'':{width}}  " + "  ".join(f"{y:>6}" for y in args.years) + "    mean")
        for name, per_year in table.items():
            values = [per_year[y][key] for y in args.years]
            print(f"{name:{width}}  " + "  ".join(f"{v:>6{fmt}}" for v in values) + f"  {np.mean(values):>6{fmt}}")


if __name__ == "__main__":
    main()
