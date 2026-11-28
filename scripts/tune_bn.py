"""Tune LightGBM and the portfolio settings separately for the beta-neutral book, on 2024 only.

    uv run python scripts/tune_bn.py tune  --dataset DIR --data-dir DIR --models DIR [--smoke]
    uv run python scripts/tune_bn.py check --dataset DIR --data-dir DIR --models DIR --config FILE

`tune` has two stages, run for the beta-neutral book and, for a fair comparison, the dollar-neutral book:
  1. model: training window start, number of leaves, minimum rows per leaf and number of trees, with
     the portfolio at its default (top/bottom 10%, half the gap). Trees are fitted without early stopping.
  2. portfolio: with the best model of stage 1, the share of stocks held, how much of the gap is
     traded, inverse-volatility weighting and (beta-neutral only) the limit on the side scaling.
Everything is fitted on rows up to 20 December 2023 and scored by trading 2024. Nothing after 2024 is read.

`check` refits the chosen configurations in the 2018-2023 walk-forward, which was not used to choose them.
"""

from __future__ import annotations

from snp500.runtime import ensure_single_openmp

ensure_single_openmp()

import argparse
import datetime as dt
import itertools
import json
import time
from pathlib import Path

import numpy as np

from snp500.baselines import ScoreStrategy, TradingConfig
from snp500.data import BarStore
from snp500.dataset import WARMUP_DAYS
from snp500.metrics import compute_metrics
from snp500.models import Gbdt, ModelSignal, information_coefficient
from snp500.portfolio import PortfolioConfig
from snp500.sim import SimConfig, simulate_many
from window_tests import Data

CAPITAL = 10_000_000
DAILY = dict(rebalance_every=None, flat_overnight=False)
DEFAULT_PORTFOLIO = dict(mode="quantile", quantile=0.1, inverse_vol=True)
START = dt.date(2024, 1, 1)


class Trees:
    """A fitted LightGBM that predicts with only its first `count` trees."""

    def __init__(self, model: Gbdt, count: int):
        self.model, self.count = model, count

    def predict(self, x):
        return self.model.booster.predict(x, num_iteration=self.count)


def make_strategy(model, trade_fraction: float, portfolio: dict) -> ScoreStrategy:
    config = TradingConfig(capital=CAPITAL, trade_fraction=trade_fraction, portfolio=PortfolioConfig(**portfolio), **DAILY)
    return ScoreStrategy(ModelSignal(model), config)


def run(store: BarStore, strategies: dict, end: dt.date) -> dict[str, dict]:
    results = simulate_many(store.panels(store.days_before(START, WARMUP_DAYS + 5), end), strategies, SimConfig(), trade_from=START)
    out = {}
    for name, result in results.items():
        m = compute_metrics(result, CAPITAL)
        out[name] = {"sharpe": m["sharpe_annualized"], "return_pct": 100 * m["return_on_capital"], "calmar": m["calmar"],
                     "max_drawdown_pct": 100 * m["max_drawdown"] / CAPITAL, "turnover": m["turnover_per_day"]}
    return out


def tune(args) -> None:
    data = Data(args.dataset)
    store = BarStore(args.data_dir)
    end = dt.date(2024, 1, 31) if args.smoke else dt.date(2024, 12, 31)
    test = data.span(2024, 2024, last_day=1231)
    daily_2024 = data.daily[test]
    starts, leaves_grid, min_data_grid, trees_grid = ((2016,), (15,), (2000,), (15,)) if args.smoke else ((2010, 2016), (7, 15, 31, 63), (500, 2000, 8000), (10, 15, 25, 50, 100))
    results: dict = {"stage1": {}, "stage2": {}}
    started = time.time()

    # ---- stage 1: the model
    fitted, strategies = {}, {}
    for first, leaves, min_data in itertools.product(starts, leaves_grid, min_data_grid):
        rows = data.span(first, 2023)
        keep = np.flatnonzero(np.isfinite(data.z[rows])) + rows.start
        model = Gbdt(num_leaves=leaves, min_data_in_leaf=min_data).fit(data.x[keep], data.z[keep], rounds=max(trees_grid))
        for count in trees_grid:
            key = f"{first}|{leaves}|{min_data}|{count}"
            fitted[key] = Trees(model, count)
            for book, beta_neutral in (("bn", True), ("dollar", False)):
                strategies[f"{key}|{book}"] = make_strategy(fitted[key], 0.5, dict(DEFAULT_PORTFOLIO, beta_neutral=beta_neutral))
        print(f"  fitted {first} leaves {leaves} min_data {min_data}  ({(time.time() - started) / 60:.1f} min)", flush=True)
    for key, model in fitted.items():
        ic, t = information_coefficient(model.predict(data.x[test][daily_2024]), data.excess[test][daily_2024], data.group[test][daily_2024])
        results["stage1"][key] = {"ic_1530": ic, "t": t}
    print(f"stage 1: backtesting {len(strategies)} strategies on 2024", flush=True)
    for name, m in run(store, strategies, end).items():
        key, book = name.rsplit("|", 1)
        results["stage1"][key][book] = m
    best = {}
    for book in ("bn", "dollar"):
        ranked = sorted(results["stage1"], key=lambda k: -results["stage1"][k][book]["sharpe"])
        best[book] = ranked[0]
        print(f"\nstage 1, {book}-neutral book" if book == "bn" else "\nstage 1, dollar-neutral book")
        print(f"{'start|leaves|min rows|trees':28}{'Sharpe':>8}{'return %':>9}{'maxDD %':>8}{'IC 15:30':>10}")
        for k in ranked[:8]:
            r = results["stage1"][k]
            print(f"{k:28}{r[book]['sharpe']:>8.2f}{r[book]['return_pct']:>9.1f}{r[book]['max_drawdown_pct']:>8.1f}{r['ic_1530']:>10.4f}")
        print(f"configurations tried {len(ranked)}; median Sharpe {np.median([results['stage1'][k][book]['sharpe'] for k in ranked]):.2f}")
    results["best_model"] = best
    (args.models / "tune_bn.json").write_text(json.dumps(results, indent=2))

    # ---- stage 2: the portfolio, with each book's best model
    portfolios = [(mode, q, fraction, inv) for (mode, q), fraction, inv in itertools.product(
        (("quantile", 0.05), ("quantile", 0.1), ("quantile", 0.2), ("rank", 0.1)), (0.25, 0.5, 1.0), (True, False))]
    if args.smoke:
        portfolios = portfolios[:2]
    strategies = {}
    for book, beta_neutral in (("bn", True), ("dollar", False)):
        model = fitted[best[book]]
        for mode, q, fraction, inv in portfolios:
            for limit in ((0.25, 0.5, 1.0) if beta_neutral and not args.smoke else (0.5,)):
                if not beta_neutral and limit != 0.5:
                    continue
                name = f"{book}|{mode}|{q}|{fraction}|{inv}|{limit if beta_neutral else 'n/a'}"
                strategies[name] = make_strategy(model, fraction, dict(mode=mode, quantile=q, inverse_vol=inv, beta_neutral=beta_neutral, beta_scale_limit=limit))
    print(f"\nstage 2: backtesting {len(strategies)} strategies on 2024", flush=True)
    results["stage2"] = run(store, strategies, end)
    for book in ("bn", "dollar"):
        names = [n for n in results["stage2"] if n.startswith(book + "|")]
        ranked = sorted(names, key=lambda n: -results["stage2"][n]["sharpe"])
        print(f"\nstage 2, {book}-neutral book (model {best[book]})")
        print(f"{'book|mode|share|fraction|inv vol|limit':44}{'Sharpe':>8}{'return %':>9}{'maxDD %':>8}{'Calmar':>8}")
        for n in ranked[:8]:
            r = results["stage2"][n]; print(f"{n:44}{r['sharpe']:>8.2f}{r['return_pct']:>9.1f}{r['max_drawdown_pct']:>8.1f}{r['calmar']:>8.2f}")
        print(f"configurations tried {len(ranked)}; median Sharpe {np.median([results['stage2'][n]['sharpe'] for n in ranked]):.2f}")
    results["best_portfolio"] = {book: max((n for n in results["stage2"] if n.startswith(book + "|")), key=lambda n: results["stage2"][n]["sharpe"]) for book in ("bn", "dollar")}
    (args.models / "tune_bn.json").write_text(json.dumps(results, indent=2))
    print(f"\ndone in {(time.time() - started) / 60:.1f} min", flush=True)


def check(args) -> None:
    """Walk-forward 2018-2023 for the chosen configurations (not used to choose them)."""
    tuned = json.loads((args.models / "tune_bn.json").read_text())
    data = Data(args.dataset)
    store = BarStore(args.data_dir)
    books = {}
    for book in ("bn", "dollar"):
        first, leaves, min_data, count = tuned["best_model"][book].split("|")
        _, mode, q, fraction, inv, limit = tuned["best_portfolio"][book].split("|")
        books[book] = dict(first=int(first), leaves=int(leaves), min_data=int(min_data), trees=int(count), mode=mode, quantile=float(q), fraction=float(fraction),
                           inverse_vol=inv == "True", limit=0.5 if limit == "n/a" else float(limit))
    print("configurations:", json.dumps(books), flush=True)
    table, daily_rows = {}, []
    for year in range(2018, 2024):
        strategies = {}
        for book, c in books.items():
            width = year - c["first"] if c["first"] == 2016 else None   # a start of 2016 means an 8-year window, 2010 an expanding one
            first = year - 8 if width is not None else 2010
            rows = data.span(first, year - 1)
            keep = np.flatnonzero(np.isfinite(data.z[rows])) + rows.start
            model = Gbdt(num_leaves=c["leaves"], min_data_in_leaf=c["min_data"]).fit(data.x[keep], data.z[keep], rounds=c["trees"])
            portfolio = dict(mode=c["mode"], quantile=c["quantile"], inverse_vol=c["inverse_vol"], beta_neutral=book == "bn", beta_scale_limit=c["limit"])
            strategies[f"gbdt_tuned_{book}"] = make_strategy(Trees(model, c["trees"]), c["fraction"], portfolio)
        start = dt.date(year, 1, 1)
        results = simulate_many(store.panels(store.days_before(start, WARMUP_DAYS + 5), dt.date(year, 12, 31)), strategies, SimConfig(), trade_from=start)
        for name, result in results.items():
            m = compute_metrics(result, CAPITAL)
            table.setdefault(name, {})[str(year)] = {"sharpe": m["sharpe_annualized"], "return_pct": 100 * m["return_on_capital"],
                                                      "max_drawdown_pct": 100 * m["max_drawdown"] / CAPITAL, "calmar": m["calmar"]}
            daily_rows += [f"{year},{d},{name},{v:.2f}" for d, v in zip(result.dates, result.pnl)]
            print(f"{year} {name}: Sharpe {m['sharpe_annualized']:.2f}, return {100 * m['return_on_capital']:.1f}%", flush=True)
        (args.models / "walk_forward_tuned_bn.json").write_text(json.dumps(table, indent=2))
        (args.models / "walk_forward_tuned_bn_daily_pnl.csv").write_text("year,date,strategy,pnl\n" + "\n".join(daily_rows) + "\n")
    print("done", flush=True)


PORTFOLIO_GRID = [(mode, q, fraction, inv) for (mode, q), fraction, inv in itertools.product(
    (("quantile", 0.05), ("quantile", 0.1), ("quantile", 0.2), ("rank", 0.1)), (0.25, 0.5, 1.0), (True, False))]
ORIGINAL_PORTFOLIO = ("quantile", 0.1, 0.5, True)


def tune_mse(args) -> None:
    """Model chosen by 2024 validation squared error (early stopping per setting); trading settings by each book's Sharpe."""
    data = Data(args.dataset)
    store = BarStore(args.data_dir)
    end = dt.date(2024, 1, 31) if args.smoke else dt.date(2024, 12, 31)
    valid = data.span(2024, 2024, last_day=1231)
    ok = np.isfinite(data.z[valid])
    x_valid, y_valid = data.x[valid][ok], data.z[valid][ok]
    test_x, test_y, test_g = (a[valid][data.daily[valid]] for a in (data.x, data.excess, data.group))
    starts, leaves_grid, min_data_grid = ((2016,), (15,), (2000,)) if args.smoke else ((2010, 2016), (7, 15, 31, 63), (500, 2000, 8000))
    results: dict = {"stage1": {}, "stage2": {}}
    started = time.time()
    fitted = {}
    for first, leaves, min_data in itertools.product(starts, leaves_grid, min_data_grid):
        rows = data.span(first, 2023)
        keep = np.flatnonzero(np.isfinite(data.z[rows])) + rows.start
        model = Gbdt(num_leaves=leaves, min_data_in_leaf=min_data).fit(data.x[keep], data.z[keep], x_valid, y_valid)
        trees = int(model.booster.best_iteration)
        key = f"{first}|{leaves}|{min_data}|{trees}"
        ic, t = information_coefficient(model.predict(test_x), test_y, test_g)
        results["stage1"][key] = {"validation_mse": float(model.booster.best_score["valid_0"]["l2"]), "ic_1530": ic, "trees": trees}
        fitted[key] = Trees(model, trees)
        print(f"  {key:22} validation MSE {results['stage1'][key]['validation_mse']:.5f}  IC {ic:+.4f}  ({(time.time() - started) / 60:.1f} min)", flush=True)
    ranked = sorted(results["stage1"], key=lambda k: results["stage1"][k]["validation_mse"])
    best = ranked[0]
    print(f"\nstage 1: lowest validation MSE")
    print(f"{'start|leaves|min rows|trees':28}{'MSE':>10}{'IC 15:30':>10}")
    for k in ranked[:8]:
        print(f"{k:28}{results['stage1'][k]['validation_mse']:>10.5f}{results['stage1'][k]['ic_1530']:>10.4f}")
    print(f"configurations tried {len(ranked)}; chosen model {best}", flush=True)
    results["best_model"] = best

    grid = PORTFOLIO_GRID[:2] if args.smoke else PORTFOLIO_GRID
    strategies = {}
    for book, beta_neutral in (("bn", True), ("dollar", False)):
        for mode, q, fraction, inv in grid:
            for limit in ((0.25, 0.5, 1.0) if beta_neutral and not args.smoke else (0.5,)):
                if not beta_neutral and limit != 0.5:
                    continue
                name = f"{book}|{mode}|{q}|{fraction}|{inv}|{limit if beta_neutral else 'n/a'}"
                strategies[name] = make_strategy(fitted[best], fraction, dict(mode=mode, quantile=q, inverse_vol=inv, beta_neutral=beta_neutral, beta_scale_limit=limit))
    print(f"\nstage 2: backtesting {len(strategies)} strategies on 2024", flush=True)
    results["stage2"] = run(store, strategies, end)
    best_portfolio = {}
    for book in ("bn", "dollar"):
        names = [n for n in results["stage2"] if n.startswith(book + "|")]
        ranked2 = sorted(names, key=lambda n: -results["stage2"][n]["sharpe"])
        best_portfolio[book] = ranked2[0]
        print(f"\nstage 2, {book} book")
        print(f"{'book|mode|share|fraction|inv vol|limit':44}{'Sharpe':>8}{'return %':>9}{'maxDD %':>8}{'Calmar':>8}")
        for n in ranked2[:6]:
            r = results["stage2"][n]; print(f"{n:44}{r['sharpe']:>8.2f}{r['return_pct']:>9.1f}{r['max_drawdown_pct']:>8.1f}{r['calmar']:>8.2f}")
        original = [n for n in names if n.startswith(f"{book}|quantile|0.1|0.5|True|")]
        if original:
            n = max(original, key=lambda n: results["stage2"][n]["sharpe"] if book == "bn" and n.endswith("|0.5") or book == "dollar" else -9)
            print(f"original trading setting ({n}): Sharpe {results['stage2'][n]['sharpe']:.2f}, rank {ranked2.index(n) + 1} of {len(ranked2)}; median Sharpe {np.median([results['stage2'][m]['sharpe'] for m in names]):.2f}")
    results["best_portfolio"] = best_portfolio
    (args.models / "tune_bn_mse.json").write_text(json.dumps(results, indent=2))
    print(f"\ndone in {(time.time() - started) / 60:.1f} min", flush=True)


def check_mse(args) -> None:
    """Walk-forward 2018-2023 of the MSE-chosen model, with the original and with the retuned trading settings."""
    tuned = json.loads((args.models / "tune_bn_mse.json").read_text())
    data = Data(args.dataset)
    store = BarStore(args.data_dir)
    first, leaves, min_data, trees = (int(v) for v in tuned["best_model"].split("|"))
    portfolios = {}
    for book in ("bn", "dollar"):
        _, mode, q, fraction, inv, limit = tuned["best_portfolio"][book].split("|")
        portfolios[book] = dict(mode=mode, quantile=float(q), fraction=float(fraction), inverse_vol=inv == "True", limit=0.5 if limit == "n/a" else float(limit))
    print("model:", dict(first=first, leaves=leaves, min_data=min_data, trees=trees), "| trading settings:", json.dumps(portfolios), flush=True)
    table, daily_rows = {}, []
    for year in range(2018, 2024):
        window_start = 2010 if first == 2010 else year - 8
        rows = data.span(window_start, year - 1)
        keep = np.flatnonzero(np.isfinite(data.z[rows])) + rows.start
        model = Trees(Gbdt(num_leaves=leaves, min_data_in_leaf=min_data).fit(data.x[keep], data.z[keep], rounds=trees), trees)
        strategies = {}
        for book, c in portfolios.items():
            strategies[f"mse_{book}_original_trading"] = make_strategy(model, 0.5, dict(mode="quantile", quantile=0.1, inverse_vol=True, beta_neutral=book == "bn"))
            strategies[f"mse_{book}_retuned_trading"] = make_strategy(model, c["fraction"], dict(mode=c["mode"], quantile=c["quantile"], inverse_vol=c["inverse_vol"], beta_neutral=book == "bn", beta_scale_limit=c["limit"]))
        start = dt.date(year, 1, 1)
        results = simulate_many(store.panels(store.days_before(start, WARMUP_DAYS + 5), dt.date(year, 12, 31)), strategies, SimConfig(), trade_from=start)
        for name, result in results.items():
            m = compute_metrics(result, CAPITAL)
            table.setdefault(name, {})[str(year)] = {"sharpe": m["sharpe_annualized"], "return_pct": 100 * m["return_on_capital"],
                                                      "max_drawdown_pct": 100 * m["max_drawdown"] / CAPITAL, "calmar": m["calmar"]}
            daily_rows += [f"{year},{d},{name},{v:.2f}" for d, v in zip(result.dates, result.pnl)]
            print(f"{year} {name}: Sharpe {m['sharpe_annualized']:.2f}, return {100 * m['return_on_capital']:.1f}%", flush=True)
        (args.models / "walk_forward_tuned_mse.json").write_text(json.dumps(table, indent=2))
        (args.models / "walk_forward_tuned_mse_daily_pnl.csv").write_text("year,date,strategy,pnl\n" + "\n".join(daily_rows) + "\n")
    print("done", flush=True)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("tune", "check", "tune-mse", "check-mse"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--data-dir", type=Path, required=True)
        p.add_argument("--models", type=Path, required=True)
        p.add_argument("--smoke", action="store_true")
    {"tune": tune, "check": check, "tune-mse": tune_mse, "check-mse": check_mse}[parser.parse_args().command](parser.parse_args())
