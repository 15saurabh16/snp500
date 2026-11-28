"""Lead-lag features, row-aligned with the existing dataset, and an out-of-sample check that the relations persist.

    uv run python scripts/build_leadlag.py --data-dir DIR --out-dir DIR [--start 2010-01-01 --end 2024-12-31]

Every 21 sessions, from the last 250 completed sessions only: daily returns with the equal-weight market removed (each stock's
own beta), standardised. The lead-lag correlation of stock i with stock j is the correlation of i's return on day t with j's
return on day t - 1 (j leads). Each stock keeps the 10 stocks with the largest absolute lagged correlation, with the signed
correlation as weight, so a stock whose past move tends to reverse in i counts negatively.

Features per row (ranked across stocks at that moment into (-0.5, 0.5), missing = 0), with residual = return minus beta times the market:
  lead_today   weighted average residual return, so far today, of the stock's leaders (sum of w r over sum of |w|)
  lead_1d      the same for the last completed session
  lead_5d      the same for the last five completed sessions
  gap_today    lead_today minus the stock's own residual return so far today (is it lagging what its leaders imply?)
  gap_1d       lead_1d minus the stock's own residual return in the last completed session
  lead_strength mean absolute lagged correlation of its leaders

Persistence check: the leaders chosen at one refresh are scored on the 21 sessions that follow (not used for the choice). The mean
of sign(weight) x out-of-sample correlation is saved to leadlag_persistence.json; if the relations were noise it would be about zero.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np

from snp500.data import BarStore
from snp500.dataset import SAMPLE_BARS, WARMUP_DAYS
from snp500.history import History
from snp500.models import MIN_CROSS_SECTION

WINDOW, REFRESH, K_LEADERS, MIN_SHARE, HOLD = 250, 21, 10, 0.8, 21
LEAD_NAMES = ["lead_today", "lead_1d", "lead_5d", "gap_today", "gap_1d", "lead_strength"]


def standardised_residuals(closes: np.ndarray):
    """closes: (T + 1, n). Returns standardised market-neutral returns (T, n) with missing = 0, eligibility mask, betas."""
    with np.errstate(all="ignore"):
        r = closes[1:] / closes[:-1] - 1
        finite = np.isfinite(r)
        ok = finite.mean(axis=0) >= MIN_SHARE
        market = np.nanmean(np.where(ok, r, np.nan), axis=1)
        x = np.where(finite, r, np.nan)
        m_c = market - np.nanmean(market)
        x_c = x - np.nanmean(x, axis=0)
        beta = np.nansum(x_c * m_c[:, None], axis=0) / np.nansum(np.where(finite, m_c[:, None] ** 2, 0.0), axis=0)
        resid = x - beta * market[:, None]
        z = (resid - np.nanmean(resid, axis=0)) / np.nanstd(resid, axis=0)
    z = np.nan_to_num(z)
    z[:, ~ok] = 0.0
    return z, ok, np.nan_to_num(beta)


def select_leaders(z: np.ndarray, ok: np.ndarray):
    """Weights (n, n): row i holds the signed lagged correlations of i's leaders. Rows of ineligible stocks are zero."""
    lag = z[1:].T @ z[:-1] / (z.shape[0] - 1)
    lag[~ok, :] = 0.0
    lag[:, ~ok] = 0.0
    np.fill_diagonal(lag, 0.0)
    top = np.argpartition(-np.abs(lag), K_LEADERS, axis=1)[:, :K_LEADERS]
    rows = np.arange(lag.shape[0])[:, None]
    weights = np.zeros_like(lag, dtype=np.float32)
    weights[np.broadcast_to(rows, top.shape), top] = lag[rows, top]
    return weights


def weighted_average(weights: np.ndarray, x: np.ndarray) -> np.ndarray:
    ok = np.isfinite(x)
    with np.errstate(all="ignore"):
        out = (weights @ np.where(ok, x, 0.0)) / (np.abs(weights) @ ok.astype(np.float32))
    return np.where(np.isfinite(out), out, np.nan)


def out_of_sample_persistence(weights: np.ndarray, z_new: np.ndarray) -> dict[str, float]:
    """Mean over the chosen pairs of sign(weight) x the correlation of i today with j yesterday, on the last HOLD sessions.
    Reported for all chosen pairs and for the strongest 5% of them (where real relations would stand out most)."""
    oos = z_new[-HOLD:].T @ z_new[-HOLD - 1:-1] / HOLD
    chosen = weights != 0
    if not chosen.any():
        return {"all": float("nan"), "top5pct": float("nan")}
    signed = np.sign(weights[chosen]) * oos[chosen]
    strong = np.abs(weights[chosen]) >= np.percentile(np.abs(weights[chosen]), 95)
    return {"all": float(signed.mean()), "top5pct": float(signed[strong].mean())}


def rank_columns(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    ranks = np.argsort(np.argsort(np.where(finite, values, np.inf), axis=0), axis=0).astype(float)
    return np.where(finite, (ranks + 0.5) / np.maximum(finite.sum(axis=0), 1) - 0.5, 0.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--start", type=dt.date.fromisoformat, default=dt.date(2010, 1, 1))
    parser.add_argument("--end", type=dt.date.fromisoformat, default=dt.date(2024, 12, 31))
    parser.add_argument("--universe-size", type=int, default=300)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    store = BarStore(args.data_dir)
    all_dates = store.dates(dt.date(1900, 1, 1), args.end)
    first = max(next(i for i, d in enumerate(all_dates) if d >= args.start) - WARMUP_DAYS - 5, 0)
    history = History()
    weights = beta = ok = None
    since = 0
    persistence: list[tuple[str, dict]] = []
    year_rows: dict[int, list] = {}
    for panel in store.panels(all_dates[first], args.end):
        history.start_day(panel)
        emit = panel.date >= args.start and len(history) >= WARMUP_DAYS
        if emit:
            if weights is None or since >= REFRESH:
                z, ok_new, beta_new = standardised_residuals(history.series("close", WINDOW + 1))
                if weights is not None:
                    persistence.append((str(panel.date), out_of_sample_persistence(weights, z)))
                weights, beta, ok, since = select_leaders(z, ok_new), beta_new, ok_new, 0
            since += 1
            closes = history.series("close", 7)
            with np.errstate(all="ignore"):
                daily = closes[1:] / closes[:-1] - 1
                eligible_market = lambda r: np.nanmean(np.where(ok, r, np.nan))  # noqa: E731
                resid_days = np.stack([d - beta * eligible_market(d) for d in daily])
            strength = np.where((weights != 0).any(axis=1), np.abs(weights).sum(axis=1) / np.maximum((weights != 0).sum(axis=1), 1), np.nan)
            lead_1d, lead_5d = weighted_average(weights, resid_days[-1]), weighted_average(weights, np.nansum(resid_days[-5:], axis=0))
            prior = history.close(1)
            universe = history.universe(args.universe_size)
        for s, t in enumerate(SAMPLE_BARS):
            if t + 1 >= panel.n_bars or not emit or not universe.any():
                continue
            members = universe & panel.traded[t]
            if members.sum() < MIN_CROSS_SECTION:
                continue
            with np.errstate(all="ignore"):
                today = panel.close[t] / prior - 1
                own_today = today - beta * eligible_market(today)
            lead_today = weighted_average(weights, np.where(ok, own_today, np.nan))
            block = np.column_stack([lead_today, lead_1d, lead_5d, lead_today - own_today, lead_1d - resid_days[-1], strength])
            idx = np.flatnonzero(members)
            year_rows.setdefault(panel.date.year, []).append((
                np.full(idx.size, panel.date.year * 10000 + panel.date.month * 100 + panel.date.day, dtype=np.int32), np.full(idx.size, t, dtype=np.int16), idx.astype(np.int16),
                rank_columns(block[idx]).astype(np.float16)))
        history.end_day(panel)
    for year, parts in sorted(year_rows.items()):
        date, bar, symbol, lead = (np.concatenate(col) for col in zip(*parts))
        np.savez(args.out_dir / f"{year}.npz", date=date, bar=bar, symbol=symbol, lead=lead)
        print(f"{year}: {len(date):,} rows", flush=True)
    summary = {}
    for key in ("all", "top5pct"):
        values = np.array([v[key] for _, v in persistence if np.isfinite(v[key])])
        if values.size:
            summary[key] = {"refreshes": int(values.size), "mean_signed_oos_correlation": float(values.mean()), "standard_error": float(values.std(ddof=1) / np.sqrt(values.size)),
                            "share_positive": float((values > 0).mean())}
    if summary:
        print("out-of-sample persistence of the chosen leaders:", json.dumps(summary), flush=True)
        (args.out_dir / "leadlag_persistence.json").write_text(json.dumps({"summary": summary, "by_refresh": persistence}, indent=2))


if __name__ == "__main__":
    main()
