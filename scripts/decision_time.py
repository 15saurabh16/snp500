"""Does the time of day at which the book is set matter? One LightGBM, scored at each of the 12 decision times.

    uv run python scripts/decision_time.py fit  --dataset DIR --out DIR
    uv run python scripts/decision_time.py eval --forecasts DIR --data-dir DIR --out FILE

`fit`: the tuned squared-error LightGBM (15 leaves, 8,000 rows per leaf, 300 trees) trained on all 12 decision times over the
eight years before each test year (rows up to 20 December of the previous year), scoring every row of the test year, 2018-2023.
`eval`: for each decision time t, the rank correlation and AUC of that time's forecasts against that time's next-day return
(the return from the fill one bar after t to the same moment the next day), and a book set once a day at t with the
original settings (top and bottom 10%, inverse volatility, half the gap). A forecast is used only at its own bar, so
half-days, which end before the later times, simply do not trade at the later times.
"""

from __future__ import annotations

from snp500.runtime import ensure_single_openmp

ensure_single_openmp()

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np

from diagnostics import day_metrics
from loss_tests import load_tabular
from snp500.baselines import ScoreStrategy, TradingConfig
from snp500.data import BarStore
from snp500.dataset import SAMPLE_BARS, WARMUP_DAYS
from snp500.metrics import compute_metrics
from snp500.portfolio import PortfolioConfig
from snp500.sim import SimConfig, simulate_many
from tune_tail import fit_objective

YEARS = range(2018, 2024)
CAPITAL = 10_000_000


class SlotSignal:
    def __init__(self, date, symbol, score, slot, n_symbols):
        self.slot, self.n, self.table = slot, n_symbols, {}
        for d in np.unique(date):
            a, b = np.searchsorted(date, d, "left"), np.searchsorted(date, d, "right")
            self.table[int(d)] = (symbol[a:b].astype(int), score[a:b].astype(float))

    def __call__(self, panel, t, history):
        out = np.full(self.n, np.nan)
        entry = self.table.get(panel.date.year * 10000 + panel.date.month * 100 + panel.date.day)
        if entry is not None and t == self.slot:
            out[entry[0]] = entry[1]
        return out


def fit(args) -> None:
    x, date, symbol, daily, key, z, excess = load_tabular(args.dataset)
    bar = (key % 1000).astype(np.int16)
    args.out.mkdir(parents=True, exist_ok=True)
    for year in YEARS:
        lo = np.searchsorted(date, (year - 8) * 10000 + 101, side="left")
        hi = np.searchsorted(date, (year - 1) * 10000 + 1220, side="right")
        rows = np.flatnonzero(np.isfinite(z[lo:hi])) + lo
        test = np.flatnonzero((date >= year * 10000 + 101) & (date <= year * 10000 + 1231))
        score = fit_objective("mse", x, z, key, rows, 15, 8000, 300)(x[test], 300)
        np.savez(args.out / f"dt_{year}.npz", date=date[test], bar=bar[test], symbol=symbol[test], score=score.astype(np.float32), excess=excess[test])
        print(f"{year}: {len(test):,} test rows", flush=True)


def evaluate(args) -> None:
    parts = [np.load(args.forecasts / f"dt_{y}.npz") for y in YEARS]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
    store = BarStore(args.data_dir)
    strategies, per_slot = {}, {}
    for slot in SAMPLE_BARS:
        m = d["bar"] == slot
        date, symbol, score, excess = d["date"][m], d["symbol"][m], d["score"][m], d["excess"][m]
        metrics = day_metrics(date, symbol, score, excess)
        per_slot[slot] = {"rank_corr": float(np.nanmean(metrics["ic"])), "auc": float(np.nanmean(metrics["auc"])), "spread_bp": float(np.nanmean(metrics["spread_bp"])), "days": int(len(metrics["days"]))}
        config = TradingConfig(capital=CAPITAL, rebalance_every=None, flat_overnight=False, trade_fraction=0.5, bars_before_close=390 - slot,
                               portfolio=PortfolioConfig(mode="quantile", quantile=0.1, inverse_vol=True))
        strategies[slot] = ScoreStrategy(SlotSignal(date, symbol, score, slot, len(store.symbols)), config)
    start = dt.date(2018, 1, 1)
    results = simulate_many(store.panels(store.days_before(start, WARMUP_DAYS + 5), dt.date(2023, 12, 31)), strategies, SimConfig(), trade_from=start)
    for slot, res in results.items():
        m = compute_metrics(res, CAPITAL)
        pnl, costs, traded = np.array(res.pnl), np.array(res.costs), np.array(res.traded_notional)
        per_slot[slot].update({"net_return_pct": 100 * m["return_on_capital"], "sharpe": m["sharpe_annualized"], "max_drawdown_pct": 100 * m["max_drawdown"] / CAPITAL,
                               "gross_edge_bp": float(1e4 * (pnl + costs).sum() / traded.sum()), "turnover_per_day": m["turnover_per_day"]})
    args.out.write_text(json.dumps({str(k): v for k, v in per_slot.items()}, indent=2))
    print(f"{'time':>6}{'rank corr':>10}{'AUC':>8}{'spread':>8}{'net %':>7}{'Sharpe':>7}{'edge bp':>8}{'turn':>6}")
    for slot, v in per_slot.items():
        hh, mm = divmod(9 * 60 + 30 + slot, 60)
        print(f"{hh:02d}:{mm:02d}{v['rank_corr']:>10.4f}{v['auc']:>8.4f}{v['spread_bp']:>8.1f}{v['net_return_pct']:>7.1f}{v['sharpe']:>7.2f}{v['gross_edge_bp']:>8.1f}{v['turnover_per_day']:>6.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fit")
    p.add_argument("--dataset", type=Path, default=Path("/tmp/snp500_data/dataset"))
    p.add_argument("--out", type=Path, default=Path("/tmp/snp500_data/forecasts_dt"))
    p = sub.add_parser("eval")
    p.add_argument("--forecasts", type=Path, default=Path("/tmp/snp500_data/forecasts_dt"))
    p.add_argument("--data-dir", type=Path, default=Path("/tmp/snp500_data/ingested"))
    p.add_argument("--out", type=Path, default=Path("/tmp/snp500_data/models/decision_time_2018_2023.json"))
    args = parser.parse_args()
    {"fit": fit, "eval": evaluate}[args.command](args)
