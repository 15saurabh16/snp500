from __future__ import annotations

import numpy as np

from snp500.sim import SimResult

TRADING_DAYS = 252


def max_drawdown(daily_pnl: np.ndarray) -> float:
    """Largest peak-to-trough fall of cumulative P&L, in dollars (the curve starts at zero)."""
    cumulative = np.concatenate([[0.0], np.cumsum(daily_pnl)])
    return float((np.maximum.accumulate(cumulative) - cumulative).max())


def compute_metrics(result: SimResult, capital: float) -> dict[str, float]:
    pnl = np.asarray(result.pnl)
    n_days = len(pnl)
    total = float(pnl.sum())
    mean = float(pnl.mean()) if n_days else 0.0
    std = float(pnl.std(ddof=1)) if n_days > 1 else 0.0
    drawdown = max_drawdown(pnl) if n_days else 0.0
    avg_exposure = float(np.mean(result.gross_exposure)) if n_days else 0.0
    years = n_days / TRADING_DAYS
    sharpe = mean / std if std > 0 else 0.0
    return {
        "days": n_days,
        "pnl": total,
        "costs": float(np.sum(result.costs)),
        "sharpe_daily": sharpe,
        "sharpe_annualized": sharpe * np.sqrt(TRADING_DAYS),
        "calmar": mean * TRADING_DAYS / drawdown if drawdown > 0 else 0.0,
        "max_drawdown": drawdown,
        "avg_gross_exposure": avg_exposure,
        "return_on_exposure": total / avg_exposure if avg_exposure > 0 else 0.0,
        "return_on_exposure_annualized": total / avg_exposure / years if avg_exposure > 0 and years > 0 else 0.0,
        "return_on_capital": total / capital,
        "return_on_capital_annualized": total / capital / years if years > 0 else 0.0,
        "turnover_per_day": float(np.mean(result.traded_notional)) / capital if n_days else 0.0,
    }


def by_year(result: SimResult) -> dict[int, SimResult]:
    out: dict[int, SimResult] = {}
    series = ("dates", "pnl", "costs", "traded_notional", "gross_exposure", "end_gross_exposure")
    for i, date in enumerate(result.dates):
        part = out.setdefault(date.year, SimResult())
        for name in series:
            getattr(part, name).append(getattr(result, name)[i])
    return out
