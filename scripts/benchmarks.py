"""Long-only benchmarks over a period, outside and inside the month-end close-out rule.

    uv run python scripts/benchmarks.py --data-dir DIR --start 2018-01-01 --end 2024-12-31 --out FILE

- buy_once_and_hold: equal dollars in every stock priced on the first day, then never traded. Profits
  stay invested, so exposure drifts with prices. Stocks that stop trading are sold at their last price
  and the cash is not reinvested.
- equal_weight_monthly: equal dollars in every stock, reset each month to the same $ amount, never flat.
- month_end_flat: the same equal-weight book under the contest rule of closing all positions at each month end.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np

from snp500.data import BarStore
from snp500.dataset import WARMUP_DAYS
from snp500.metrics import compute_metrics, max_drawdown
from snp500.sim import SimConfig, simulate_many
from snp500.strategies import BuyAndHold

CAPITAL = 10_000_000


class BuyOnceAndHold:
    def __init__(self, capital: float, start: dt.date):
        self.capital, self.start = capital, start
        self.shares: np.ndarray | None = None
        self.count = 0

    def targets(self, panel):
        n_bars = panel.close.shape[0]
        if self.shares is None:
            if panel.date < self.start:
                return np.zeros_like(panel.close)
            first = panel.close[0]
            ok = np.isfinite(first)
            self.count = int(ok.sum())
            self.shares = np.where(ok, self.capital / ok.sum() / np.where(ok, first, 1.0), 0.0)
        else:
            self.shares = self.shares * panel.split_ratio
        return np.tile(self.shares, (n_bars, 1))


def summarise(result, capital: float) -> dict:
    pnl = np.asarray(result.pnl)
    equity = capital + np.cumsum(pnl)
    returns = pnl[1:] / equity[:-1]
    days = len(pnl)
    years = days / 252
    by_year = {}
    for year in sorted({d.year for d in result.dates}):
        index = [i for i, d in enumerate(result.dates) if d.year == year]
        start = equity[index[0] - 1] if index[0] > 0 else capital
        by_year[str(year)] = float(100 * (equity[index[-1]] / start - 1))
    peak = np.maximum.accumulate(np.concatenate([[capital], equity]))
    brief = compute_metrics(result, capital)
    return {
        "days": days,
        "final_value": float(equity[-1]),
        "total_return_pct": float(100 * (equity[-1] / capital - 1)),
        "annualized_return_pct": float(100 * ((equity[-1] / capital) ** (1 / years) - 1)),
        "annualized_volatility_pct": float(100 * returns.std(ddof=1) * np.sqrt(252)),
        "sharpe_on_returns": float(returns.mean() / returns.std(ddof=1) * np.sqrt(252)),
        "sharpe_on_dollar_pnl": float(brief["sharpe_annualized"]),
        "max_drawdown_pct": float(100 * ((peak[1:] - equity) / peak[1:]).max()),
        "calmar_brief": float(brief["calmar"]),
        "by_year_pct": by_year,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--start", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--end", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    store = BarStore(args.data_dir)
    warm = store.days_before(args.start, WARMUP_DAYS + 5)

    hold = BuyOnceAndHold(CAPITAL, args.start)
    never_flat = SimConfig(flatten_every=10**9)
    first = simulate_many(store.panels(warm, args.end), {"buy_once_and_hold": hold, "equal_weight_monthly": BuyAndHold(CAPITAL)}, never_flat, trade_from=args.start)
    second = simulate_many(store.panels(warm, args.end), {"month_end_flat": BuyAndHold(CAPITAL)}, SimConfig(flatten_every="month"), trade_from=args.start)
    results = {**first, **second}
    out = {"stocks_held_at_start": hold.count, **{name: summarise(r, CAPITAL) for name, r in results.items()}}
    args.out.write_text(json.dumps(out, indent=2))
    print(f"stocks bought on the first day: {hold.count}")
    keys = ["total_return_pct", "annualized_return_pct", "annualized_volatility_pct", "sharpe_on_returns", "sharpe_on_dollar_pnl", "max_drawdown_pct", "calmar_brief"]
    print(f"{'':28}" + "".join(f"{n:>22}" for n in results))
    for k in keys:
        print(f"{k:28}" + "".join(f"{out[n][k]:>22.2f}" for n in results))
    years = list(out["buy_once_and_hold"]["by_year_pct"])
    print(f"\n{'return by year (%)':28}" + "".join(f"{y:>8}" for y in years))
    for n in results:
        print(f"{n:28}" + "".join(f"{out[n]['by_year_pct'][y]:>8.1f}" for y in years))


if __name__ == "__main__":
    main()
