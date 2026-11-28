"""Upper bound for the 10% strategy: a model that knows each stock's next-day return exactly.

    uv run python scripts/oracle.py --forecasts DIR --data-dir DIR --out FILE [--first 2018 --last 2023]

The score is the realised next-day excess return itself, for the same stocks and times as the saved forecasts (15:30).
It trades through the simulator with the book's rules: top and bottom 10%, inverse-volatility weights, 2% cap, 1 bp per
trade, closed at each month end. "Half gap" is the original setting; "full gap" moves the whole way to the new target each day,
which is the true one-day hold a perfect forecast would want. Look-ahead on purpose: this is a ceiling, not a strategy.
"""

from __future__ import annotations

from snp500.runtime import ensure_single_openmp

ensure_single_openmp()

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np

from diagnostics import ForecastSignal
from snp500.baselines import ScoreStrategy, TradingConfig
from snp500.data import BarStore
from snp500.dataset import WARMUP_DAYS
from snp500.metrics import compute_metrics
from snp500.portfolio import PortfolioConfig
from snp500.sim import SimConfig, simulate_many

CAPITAL = 10_000_000

parser = argparse.ArgumentParser()
parser.add_argument("--forecasts", type=Path, required=True)
parser.add_argument("--data-dir", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--first", type=int, default=2018)
parser.add_argument("--last", type=int, default=2023)
args = parser.parse_args()

years = range(args.first, args.last + 1)
parts = [np.load(args.forecasts / f"lightgbm_{y}.npz") for y in years]
date, symbol, excess = (np.concatenate([p[k] for p in parts]) for k in ("date", "symbol", "excess"))
lightgbm = np.concatenate([p["score"][:, 0] for p in parts])
store = BarStore(args.data_dir)
n_symbols = len(store.symbols)
recorded: dict[str, dict] = {}


def strategy(name, score, fraction, inverse_vol=True):
    config = TradingConfig(capital=CAPITAL, rebalance_every=None, flat_overnight=False, trade_fraction=fraction,
                           portfolio=PortfolioConfig(mode="quantile", quantile=0.1, inverse_vol=inverse_vol))
    s = ScoreStrategy(ForecastSignal(date, symbol, score, n_symbols), config)
    recorded[name] = {}
    s.on_weights = lambda d, w, name=name: recorded[name].__setitem__(d.year * 10000 + d.month * 100 + d.day, w.copy())
    return s


strategies = {
    "oracle, half gap (original setting)": strategy("a", excess, 0.5),
    "oracle, full gap, inverse vol": strategy("b", excess, 1.0),
    "oracle, full gap, equal weight": strategy("c", excess, 1.0, inverse_vol=False),
    "LightGBM, half gap (reference)": strategy("d", lightgbm, 0.5),
}
keys = dict(zip(strategies, "abcd"))
start = dt.date(args.first, 1, 1)
results = simulate_many(store.panels(store.days_before(start, WARMUP_DAYS + 5), dt.date(args.last, 12, 31)), strategies, SimConfig(), trade_from=start)

by_day = {}
for d in np.unique(date):
    a, b = np.searchsorted(date, d, "left"), np.searchsorted(date, d, "right")
    r = np.full(n_symbols, np.nan)
    r[symbol[a:b].astype(int)] = excess[a:b]
    by_day[int(d)] = r

out = {}
for name, res in results.items():
    m = compute_metrics(res, CAPITAL)
    sim_days = np.array([x.year * 10000 + x.month * 100 + x.day for x in res.dates])
    pnl, costs, traded = np.array(res.pnl), np.array(res.costs), np.array(res.traded_notional)
    spreads = []
    for d, w in recorded[keys[name]].items():
        r = by_day.get(d)
        if r is None:
            continue
        long, short = (w > 0) & np.isfinite(r), (w < 0) & np.isfinite(r)
        if long.any() and short.any():
            spreads.append(1e4 * ((w[long] * r[long]).sum() / w[long].sum() - (w[short] * r[short]).sum() / w[short].sum()))
    out[name] = {
        "total_return_pct": 100 * m["return_on_capital"], "return_per_year_pct": {str(y): float(100 * pnl[sim_days // 10000 == y].sum() / CAPITAL) for y in years},
        "sharpe": m["sharpe_annualized"], "calmar": m["calmar"], "max_drawdown_pct": 100 * m["max_drawdown"] / CAPITAL, "return_on_exposure_pct": 100 * m["return_on_exposure"],
        "mean_daily_pnl_pct_of_capital": float(100 * pnl.mean() / CAPITAL), "gross_edge_bp_per_dollar_traded": float(1e4 * (pnl + costs).sum() / traded.sum()),
        "turnover_per_day": m["turnover_per_day"], "weighted_spread_bp_per_day": float(np.mean(spreads)), "costs_pct_of_capital": float(100 * costs.sum() / CAPITAL),
    }
    print(f"{name}\n  total return {out[name]['total_return_pct']:.0f}% over {len(years)} years; per year {[round(v) for v in out[name]['return_per_year_pct'].values()]}; "
          f"Sharpe {m['sharpe_annualized']:.1f}; max drawdown {out[name]['max_drawdown_pct']:.1f}%; weighted spread {out[name]['weighted_spread_bp_per_day']:.0f} bp/day; "
          f"gross edge {out[name]['gross_edge_bp_per_dollar_traded']:.0f} bp; turnover {m['turnover_per_day']:.2f}", flush=True)
args.out.write_text(json.dumps(out, indent=2))
