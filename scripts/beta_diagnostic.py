"""Realised market beta of strategy P&L.

Regresses each strategy's daily P&L (as a fraction of capital) on the equal-weight average daily
return of the stocks, year by year and pooled:

    pnl(d) / capital = alpha + beta x market(d) + noise

    uv run python scripts/beta_diagnostic.py --data-dir DIR --models DIR [--out FILE]

P&L files used when present, all in the models directory:
    walk_forward_pnl_daily_pnl.csv   walk-forward refits for 2018-2023 (ridge, LightGBM, baselines)
    wf_transformer_all_daily_pnl.csv walk-forward of the all-times transformer
    daily_2024.csv (--daily-2024)    the tuned models traded on 2024; written by `evaluate --daily-csv`
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from pathlib import Path

import numpy as np

from snp500.data import BarStore

CAPITAL = 10_000_000
FIRST_YEAR, LAST_YEAR = 2018, 2024
RENAME_2024 = {
    "daily_reversal_5": "daily_reversal_5",
    "ridge_quantile": "ridge/daily_half_quantile",
    "gbdt_quantile": "gbdt/daily_half_quantile",
    "mlp_quantile": "mlp/daily_half_quantile",
    "transformer_quantile": "transformer/daily_half_quantile",
    "blend_gbdt_mlp_quantile": "gbdt+mlp/daily_half_quantile",
}


def market_returns(store: BarStore, cache: Path, first_year: int = FIRST_YEAR, last_year: int = LAST_YEAR) -> dict[dt.date, float]:
    """Equal-weight average close-to-close return of the stocks that traded each day."""
    if cache.exists():
        return {dt.date.fromisoformat(r["date"]): float(r["ret"]) for r in csv.DictReader(cache.open())}
    start = store.days_before(dt.date(first_year, 1, 1), 1)
    out, prev, rows = {}, None, ["date,ret,stocks"]
    for panel in store.panels(start, dt.date(last_year, 12, 31)):
        last = panel.close[-1]
        if prev is not None:
            adjusted = prev / panel.split_ratio
            with np.errstate(invalid="ignore", divide="ignore"):
                ret = last / adjusted - 1
            ok = panel.traded.any(axis=0) & np.isfinite(ret) & np.isfinite(adjusted)
            # A clip at +/-50% guards against a split the detector missed.
            out[panel.date] = float(np.clip(ret[ok], -0.5, 0.5).mean())
            rows.append(f"{panel.date},{out[panel.date]:.8f},{int(ok.sum())}")
        prev = last
    cache.write_text("\n".join(rows) + "\n")
    return out


def load_pnl(models: Path, daily_2024: Path, daily_2024_bn: Path) -> dict[str, dict[dt.date, float]]:
    pnl: dict[str, dict[dt.date, float]] = {}
    for name in ("walk_forward_pnl_daily_pnl.csv", "wf_transformer_all_daily_pnl.csv"):
        path = models / name
        if path.exists():
            for r in csv.DictReader(path.open()):
                pnl.setdefault(r["strategy"], {})[dt.date.fromisoformat(r["date"])] = float(r["pnl"])
    if daily_2024_bn.exists():
        labels = {"ridge": "ridge", "gbdt": "gbdt", "mlp": "mlp", "transformer": "transformer", "blend_gbdt_mlp": "gbdt+mlp"}
        for r in csv.DictReader(daily_2024_bn.open()):
            date = dt.date.fromisoformat(r["date"])
            for key, label in labels.items():
                pnl.setdefault(f"{label}/daily_half_quantile_bn", {})[date] = float(r[f"{key}_q_bn"])
    if daily_2024.exists():
        for r in csv.DictReader(daily_2024.open()):
            date = dt.date.fromisoformat(r["date"])
            for column, label in RENAME_2024.items():
                if column in r:
                    pnl.setdefault(label, {})[date] = float(r[column])
    return pnl


def regress(y: np.ndarray, x: np.ndarray) -> dict[str, float]:
    n = len(y)
    sxx = ((x - x.mean()) ** 2).sum()
    beta = ((x - x.mean()) * (y - y.mean())).sum() / sxx
    alpha = y.mean() - beta * x.mean()
    resid = y - alpha - beta * x
    se = np.sqrt((resid**2).sum() / (n - 2) / sxx)
    total, explained = y.sum(), beta * x.sum()
    return {
        "beta": float(beta), "t": float(beta / se), "r2": float(1 - (resid**2).sum() / ((y - y.mean()) ** 2).sum()),
        "days": n, "total_pct": float(100 * total), "market_pct": float(100 * explained), "residual_pct": float(100 * (total - explained)),
    }


def worst_drawdown(y: np.ndarray, x: np.ndarray, beta: float, dates: list[dt.date]) -> dict[str, float | str]:
    """The year's largest peak-to-trough fall of cumulative P&L, split into the part explained by
    the market (beta x market return over the same days) and the residual."""
    cumulative = np.concatenate([[0.0], np.cumsum(y)])
    fall = np.maximum.accumulate(cumulative) - cumulative
    trough = int(fall.argmax())
    peak = int(cumulative[: trough + 1].argmax())
    window = slice(peak, trough)
    pnl = float(y[window].sum())
    return {
        "drawdown_pct": float(100 * fall[trough]), "from": str(dates[peak]) if peak < len(dates) else "", "to": str(dates[trough - 1]) if trough > 0 else "",
        "market_move_pct": float(100 * x[window].sum()), "pnl_market_pct": float(100 * beta * x[window].sum()),
        "pnl_residual_pct": float(100 * (pnl - beta * x[window].sum())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--daily-2024", type=Path, default=Path("/tmp/snp500_data/daily_2024.csv"))
    parser.add_argument("--daily-2024-bn", type=Path, default=Path("/tmp/snp500_data/daily_2024_bn.csv"))
    args = parser.parse_args()

    market = market_returns(BarStore(args.data_dir), args.models / "market_returns.csv")
    pnl = load_pnl(args.models, args.daily_2024, args.daily_2024_bn)
    years = range(FIRST_YEAR, LAST_YEAR + 1)
    result = {"market_pct": {}}
    for year in years:
        result["market_pct"][str(year)] = 100 * sum(v for d, v in market.items() if d.year == year)
    for name, series in pnl.items():
        result[name] = {}
        pooled_y, pooled_x = [], []
        for year in years:
            dates = sorted(d for d in series if d.year == year and d in market)
            if len(dates) < 60:
                continue
            y = np.array([series[d] for d in dates]) / CAPITAL
            x = np.array([market[d] for d in dates])
            result[name][str(year)] = regress(y, x)
            result[name][str(year)].update({f"dd_{k}": v for k, v in worst_drawdown(y, x, result[name][str(year)]["beta"], dates).items()})
            pooled_y.append(y)
            pooled_x.append(x)
        if pooled_y:
            result[name]["all"] = regress(np.concatenate(pooled_y), np.concatenate(pooled_x))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2))

    cols = [str(y) for y in years] + ["all"]
    width = max(len(n) for n in result)
    print(f"{'equal-weight market, sum of daily returns (%)':{width}}" + "".join(f"{result['market_pct'].get(c, float('nan')):>8.1f}" for c in cols[:-1]))
    for title, key, fmt in (("beta", "beta", ".2f"), ("t-statistic of beta", "t", ".1f"), ("R-squared", "r2", ".2f"),
                            ("P&L from market exposure (% of capital)", "market_pct", ".1f"), ("residual P&L (% of capital)", "residual_pct", ".1f")):
        print(f"\n{title}\n{'':{width}}" + "".join(f"{c:>8}" for c in cols))
        for name, per_year in result.items():
            if name == "market_pct":
                continue
            print(f"{name:{width}}" + "".join(f"{per_year[c][key]:>8{fmt}}" if c in per_year else f"{'':>8}" for c in cols))
    print("\nWorst drawdown of each year: size, dates, market move over those days, and the P&L split into market exposure and residual (all % of capital)")
    for year in ("2020", "2021", "2022"):
        print(f"\n{year}\n{'':{width}}{'drawdown':>10}  {'from':>11}{'to':>12}{'market':>8}{'P&L mkt':>9}{'P&L rest':>9}")
        for name, per_year in result.items():
            if name != "market_pct" and year in per_year:
                r = per_year[year]
                print(f"{name:{width}}{r['dd_drawdown_pct']:>10.1f}  {r['dd_from']:>11}{r['dd_to']:>12}{r['dd_market_move_pct']:>8.1f}{r['dd_pnl_market_pct']:>9.1f}{r['dd_pnl_residual_pct']:>9.1f}")


if __name__ == "__main__":
    main()
