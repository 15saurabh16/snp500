"""Fit ridge and GBDT forecasts and tune them on the tuning year.

    uv run python scripts/tune.py fit   --dataset DIR --out DIR
    uv run python scripts/tune.py trade --data-dir DIR --out DIR

`fit` trains each (horizon, start year, model) on data up to the end of TRAIN_END and reports the
rank correlation with realised returns in TUNE_YEAR. `trade` backtests the saved models in
TUNE_YEAR over a grid of trading settings.
"""

from __future__ import annotations

from snp500.runtime import ensure_single_openmp

ensure_single_openmp()

import argparse
import datetime as dt
import itertools
import json
from pathlib import Path

import numpy as np

from snp500.baselines import ScoreStrategy, TradingConfig
from snp500.data import BarStore
from snp500.dataset import HORIZONS, WARMUP_DAYS, load_dataset
from snp500.metrics import compute_metrics
from snp500.models import Gbdt, ModelSignal, Ridge, information_coefficient, load_model
from snp500.portfolio import PortfolioConfig
from snp500.sim import SimConfig, simulate_many

TRAIN_END, TUNE_YEAR = 2023, 2024
START_YEARS = (2010, 2016, 2020)
# Training rows after this date have multi-day labels that reach into the tuning year.
PURGE_AFTER = 20231220
CAPITAL = 10_000_000


def fit(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tune = load_dataset(args.dataset, [TUNE_YEAR])
    tune_group = tune["date"].astype(np.int64) * 1000 + tune["bar"]
    rows = []
    for start in START_YEARS:
        train = load_dataset(args.dataset, list(range(start, TRAIN_END + 1)))
        keep_dates = train["date"] <= PURGE_AFTER
        for h, horizon in enumerate(HORIZONS):
            ok = np.isfinite(train["z"][:, h]) & keep_dates
            x, y = train["x"][ok], train["z"][ok, h].astype(np.float64)
            ok_tune = np.isfinite(tune["z"][:, h])
            candidates = {f"ridge_a{alpha:g}": Ridge(alpha).fit(x, y) for alpha in (1e-3, 1e-1)}
            candidates["gbdt"] = Gbdt().fit(x, y, tune["x"][ok_tune], tune["z"][ok_tune, h])
            for kind, model in candidates.items():
                name = f"{kind}_{horizon}_from{start}"
                prediction = model.predict(tune["x"])
                ic, t_stat = information_coefficient(prediction, tune["excess"][:, h], tune_group)
                model.save(out / (name + (".json" if kind.startswith("ridge") else ".txt")))
                rows.append({"model": name, "kind": kind, "horizon": horizon, "start": start, "ic": ic, "t": t_stat, "train_rows": int(ok.sum())})
                print(f"{name:32} IC {ic:+.4f}  t {t_stat:+6.1f}  rows {ok.sum():,}", flush=True)
    (out / "fit_results.json").write_text(json.dumps(rows, indent=2))


def trading_grid(horizon: str) -> list[dict]:
    if horizon in ("h30", "eod"):
        base = [dict(rebalance_every=30, flat_overnight=True, trade_fraction=f) for f in (1.0, 0.5)]
    elif horizon == "d1":
        base = [dict(rebalance_every=30, flat_overnight=False, trade_fraction=f) for f in (1.0, 0.3, 0.1)]
        base += [dict(rebalance_every=None, flat_overnight=False, trade_fraction=f) for f in (1.0, 0.5)]
    else:
        base = [dict(rebalance_every=30, flat_overnight=False, trade_fraction=f) for f in (0.3, 0.1, 0.03)]
        base += [dict(rebalance_every=None, flat_overnight=False, trade_fraction=f) for f in (1.0, 0.5, 0.25)]
    portfolios = [dict(mode="rank"), dict(mode="quantile", quantile=0.1)]
    return [dict(trading=t, portfolio=p) for t, p in itertools.product(base, portfolios)]


def trade(args) -> None:
    out = Path(args.out)
    fits = json.loads((out / "fit_results.json").read_text())
    # Per horizon and model family, trade the start year and ridge penalty with the best tuning-year IC.
    best = {}
    for row in fits:
        key = (row["horizon"], row["kind"].split("_")[0])
        if key not in best or row["ic"] > best[key]["ic"]:
            best[key] = row
    strategies, settings = {}, {}
    for (horizon, family), row in best.items():
        suffix = ".json" if family == "ridge" else ".txt"
        model = load_model(out / (row["model"] + suffix))
        for i, choice in enumerate(trading_grid(horizon)):
            name = f"{row['model']}#{i}"
            config = TradingConfig(capital=CAPITAL, portfolio=PortfolioConfig(**choice["portfolio"]), **choice["trading"])
            strategies[name] = ScoreStrategy(ModelSignal(model), config)
            settings[name] = dict(model=row["model"] + suffix, **choice)
    print(f"backtesting {len(strategies)} settings on {TUNE_YEAR}", flush=True)
    store = BarStore(args.data_dir)
    start = dt.date(TUNE_YEAR, 1, 1)
    results = simulate_many(
        store.panels(store.days_before(start, WARMUP_DAYS + 5), dt.date(TUNE_YEAR, 12, 31)), strategies, SimConfig(), trade_from=start
    )
    rows = []
    for name, result in results.items():
        m = compute_metrics(result, CAPITAL)
        rows.append({"name": name, **settings[name], "sharpe": m["sharpe_annualized"], "return_pct": 100 * m["return_on_capital"],
                     "gross_return_pct": 100 * (m["pnl"] + m["costs"]) / CAPITAL, "turnover": m["turnover_per_day"],
                     "max_drawdown_pct": 100 * m["max_drawdown"] / CAPITAL, "calmar": m["calmar"]})
    rows.sort(key=lambda r: -r["sharpe"])
    (out / "trade_results.json").write_text(json.dumps(rows, indent=2))
    print(f"{'setting':34}{'sharpe':>7}{'net %':>7}{'gross %':>8}{'turn/day':>9}{'maxDD %':>8}  trading / portfolio")
    for r in rows:
        t = r["trading"]
        how = f"every {t['rebalance_every'] or 'day'}, frac {t['trade_fraction']}, {'intraday' if t['flat_overnight'] else 'overnight'}, {r['portfolio']['mode']}"
        print(f"{r['name']:34}{r['sharpe']:>7.2f}{r['return_pct']:>7.1f}{r['gross_return_pct']:>8.1f}{r['turnover']:>9.2f}{r['max_drawdown_pct']:>8.1f}  {how}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fit")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("trade")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"fit": fit, "trade": trade}[args.command](args)
