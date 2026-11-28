"""Plan 2, phase 1: forecast, tail and turnover diagnostics (D1 to D8) from saved walk-forward forecasts.

    uv run python scripts/diagnostics.py --forecasts DIR --data-dir DIR --models DIR --out FILE [--models-list lightgbm ridge ...]

For every model and every day at the 15:30 decision time it measures how well the forecast ranks the next-day
excess returns, how stable the forecast and its tails are from one day to the next, and (through the simulator, with
the original trading settings) how much gross profit each dollar traded earns against the 1 bp cost, and the
weighted long-short spread of the book the simulator actually holds.
"""

from __future__ import annotations

from snp500.runtime import ensure_single_openmp

ensure_single_openmp()

import argparse
import csv
import datetime as dt
import json
from pathlib import Path

import numpy as np

from snp500.baselines import ScoreStrategy, TradingConfig
from snp500.data import BarStore
from snp500.dataset import WARMUP_DAYS
from snp500.metrics import compute_metrics
from snp500.portfolio import PortfolioConfig
from snp500.sim import SimConfig, simulate_many

CAPITAL = 10_000_000
YEARS = range(2018, 2025)
BAND = 0.02
ALL_MODELS = ["lightgbm", "lightgbm_1530", "ridge", "mlp", "gru", "transformer"]


def ranks(values: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(values, kind="stable"), kind="stable").astype(float)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5:
        return np.nan
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def average_ranks(values: np.ndarray) -> np.ndarray:
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2.0)[inverse]


def load(forecasts: Path, name: str):
    parts = [np.load(forecasts / f"{name}_{y}.npz") for y in YEARS if (forecasts / f"{name}_{y}.npz").exists()]
    if len(parts) != len(list(YEARS)):
        return None
    return {k: np.concatenate([p[k] for p in parts]) for k in ("date", "symbol", "score", "excess", "z")}


def day_metrics(date, symbol, score, excess) -> dict[str, np.ndarray]:
    """All per-day measures for one model. `score` is one column of forecasts."""
    days = np.unique(date)
    n = len(days)
    out = {k: np.full(n, np.nan) for k in ("ic", "spread_bp", "tail_ic_top", "tail_ic_bottom", "hit_top", "hit_bottom", "persistence",
                                           "overlap_top", "overlap_bottom", "near_top", "near_bottom", "auc", "combined_tail_ic")}
    out["deciles_bp"] = np.full((n, 10), np.nan)
    out["days"] = days
    starts = np.searchsorted(date, days, side="left")
    ends = np.searchsorted(date, days, side="right")
    previous = None
    for i, (a, b) in enumerate(zip(starts, ends)):
        s, r, sym = score[a:b].astype(float), excess[a:b].astype(float), symbol[a:b]
        ok = np.isfinite(s) & np.isfinite(r)
        s, r, sym = s[ok], r[ok], sym[ok]
        m = len(s)
        if m < 40:
            previous = None
            continue
        rank_s = ranks(s)
        pct = (rank_s + 0.5) / m
        decile = np.minimum((rank_s * 10 / m).astype(int), 9)
        counts = np.bincount(decile, minlength=10)
        means = np.bincount(decile, weights=r, minlength=10) / np.maximum(counts, 1)
        out["deciles_bp"][i] = 1e4 * means
        out["spread_bp"][i] = 1e4 * (means[9] - means[0])
        out["ic"][i] = spearman(s, r)
        top, bottom = decile == 9, decile == 0
        out["tail_ic_top"][i] = spearman(s[top], r[top])
        out["tail_ic_bottom"][i] = spearman(s[bottom], r[bottom])
        union = top | bottom
        out["combined_tail_ic"][i] = spearman(s[union], r[union])
        n_top, n_bottom = int(top.sum()), int(bottom.sum())
        out["auc"][i] = (average_ranks(r[union])[top[union]].sum() - n_top * (n_top + 1) / 2) / (n_top * n_bottom)
        rank_r = ranks(r) / m
        out["hit_top"][i] = float((rank_r[top] >= 0.7).mean())
        out["hit_bottom"][i] = float((rank_r[bottom] < 0.3).mean())
        if previous is not None:
            psym, ppct, ptop, pbottom, ps = previous
            common, ia, ib = np.intersect1d(psym, sym, return_indices=True)
            if len(common) >= 20:
                out["persistence"][i] = spearman(ps[ia], s[ib])
            for label, now, before, cutoff, key in (("top", top, ptop, 0.9, "top"), ("bottom", bottom, pbottom, 0.1, "bottom")):
                now_set, before_set = set(sym[now]), set(psym[before])
                if now_set:
                    out[f"overlap_{key}"][i] = len(now_set & before_set) / len(now_set)
                changed = (now_set ^ before_set)
                if changed:
                    pct_now = dict(zip(sym, pct)); pct_before = dict(zip(psym, ppct))
                    near = sum(1 for k in changed if abs(pct_now.get(k, 9) - cutoff) <= BAND or abs(pct_before.get(k, 9) - cutoff) <= BAND)
                    out[f"near_{key}"][i] = near / len(changed)
        previous = (sym, pct, top, bottom, s)
    return out


class ForecastSignal:
    def __init__(self, date, symbol, score, n_symbols):
        self.table, self.n = {}, n_symbols
        for d in np.unique(date):
            a, b = np.searchsorted(date, d, "left"), np.searchsorted(date, d, "right")
            self.table[int(d)] = (symbol[a:b].astype(int), score[a:b].astype(float))

    def __call__(self, panel, t, history):
        out = np.full(self.n, np.nan)
        entry = self.table.get(panel.date.year * 10000 + panel.date.month * 100 + panel.date.day)
        if entry is not None:
            out[entry[0]] = entry[1]
        return out


def block_bootstrap(diff_by_day: np.ndarray, days: np.ndarray, draws: int = 4000, seed: int = 0):
    """Mean difference and 95% interval, resampling whole months."""
    months = days // 100
    keys = np.unique(months)
    sums = np.array([np.nansum(diff_by_day[months == k]) for k in keys])
    counts = np.array([np.sum(np.isfinite(diff_by_day[months == k])) for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(draws, len(keys)))
    boot = sums[idx].sum(axis=1) / np.maximum(counts[idx].sum(axis=1), 1)
    return float(np.nansum(diff_by_day) / np.isfinite(diff_by_day).sum()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def sharpe_difference(pnl_a: np.ndarray, pnl_b: np.ndarray, dates: np.ndarray, draws: int = 10000, seed: int = 0) -> dict:
    """Annualised Sharpe of A minus B on the same days, with a 95% interval from resampling whole months (the same months for both)."""
    months = np.array([d // 100 for d in dates])
    keys = np.unique(months)
    n = np.array([(months == k).sum() for k in keys], dtype=float)
    stats = {}
    for name, pnl in (("a", pnl_a), ("b", pnl_b)):
        stats[name] = (np.array([pnl[months == k].sum() for k in keys]), np.array([(pnl[months == k] ** 2).sum() for k in keys]))

    def sharpe(index):
        out = []
        for name in ("a", "b"):
            total, squares = stats[name][0][index].sum(axis=-1), stats[name][1][index].sum(axis=-1)
            count = n[index].sum(axis=-1)
            variance = (squares - total**2 / count) / (count - 1)
            out.append(total / count / np.sqrt(variance) * np.sqrt(252))
        return out

    point_a, point_b = (float(v) for v in sharpe(np.arange(len(keys))))
    rng = np.random.default_rng(seed)
    boot_a, boot_b = sharpe(rng.integers(0, len(keys), size=(draws, len(keys))))
    diff = boot_a - boot_b
    return {"sharpe_a": point_a, "sharpe_b": point_b, "mean": point_a - point_b, "low": float(np.percentile(diff, 2.5)), "high": float(np.percentile(diff, 97.5)), "share_positive": float((diff > 0).mean())}


def summarise(metrics: dict, mask: np.ndarray) -> dict:
    def mean(k):
        v = metrics[k][mask]; v = v[np.isfinite(v)]
        return float(v.mean()) if len(v) else float("nan")
    spread = metrics["spread_bp"][mask]; spread = spread[np.isfinite(spread)]
    deciles = np.nanmean(metrics["deciles_bp"][mask], axis=0)
    steps = int(sum(deciles[k + 1] > deciles[k] for k in range(9)))
    wspread = metrics["wspread_bp"][mask] if "wspread_bp" in metrics else np.array([])
    wspread = wspread[np.isfinite(wspread)]
    weighted = {"wspread_bp": float(wspread.mean()), "wspread_t": float(wspread.mean() / wspread.std(ddof=1) * np.sqrt(len(wspread)))} if len(wspread) > 2 else {}
    return {**weighted, "days": int(mask.sum()), "ic": mean("ic"), "spread_bp": mean("spread_bp"), "spread_t": float(spread.mean() / spread.std(ddof=1) * np.sqrt(len(spread))) if len(spread) > 2 else float("nan"),
            "deciles_bp": [float(x) for x in deciles], "monotonic_steps": steps, "decile_rank_corr": spearman(np.arange(10.0), deciles),
            "tail_ic": float(np.nanmean([mean("tail_ic_top"), mean("tail_ic_bottom")])), "combined_tail_ic": mean("combined_tail_ic"), "auc": mean("auc"), "hit_top": mean("hit_top"), "hit_bottom": mean("hit_bottom"),
            "persistence": mean("persistence"), "overlap_top": mean("overlap_top"), "overlap_bottom": mean("overlap_bottom"),
            "replaced_top": 1 - mean("overlap_top"), "near_boundary_share": float(np.nanmean([mean("near_top"), mean("near_bottom")]))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--forecasts", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models-list", nargs="*", default=ALL_MODELS)
    parser.add_argument("--skip-simulation", action="store_true")
    parser.add_argument("--first-year", type=int, default=2018)
    parser.add_argument("--last-year", type=int, default=2024, help="last test year included (2023 leaves out the 2024 tuning year)")
    parser.add_argument("--baseline", default="lightgbm", help="model the paired differences are taken against")
    args = parser.parse_args()
    global YEARS
    YEARS = range(args.first_year, args.last_year + 1)

    data = {m: load(args.forecasts, m) for m in args.models_list}
    data = {m: d for m, d in data.items() if d is not None}
    print("models with complete forecasts:", list(data), flush=True)
    base = next(iter(data.values()))
    for m, d in data.items():
        assert np.array_equal(d["date"], base["date"]) and np.array_equal(d["symbol"], base["symbol"]), f"{m}: rows differ from the others"

    per_day, columns = {}, {}
    for m, d in data.items():
        columns[m] = {"main": d["score"].mean(axis=1)}
        if d["score"].shape[1] > 1:
            columns[m].update({f"seed{k}": d["score"][:, k] for k in range(d["score"].shape[1])})
            columns[m]["seeds0to2"] = d["score"][:, :3].mean(axis=1)
        per_day[m] = day_metrics(d["date"], d["symbol"], columns[m]["main"], d["excess"])
        print(f"  diagnostics done for {m}", flush=True)
    days = next(iter(per_day.values()))["days"]

    # volatility regimes: terciles of trailing 20-day realised volatility of the equal-weight market (description only)
    market = {int(r["date"].replace("-", "")): float(r["ret"]) for r in csv.DictReader((args.models / "market_returns.csv").open())}
    mdays = sorted(market)
    vol = {}
    for i, d in enumerate(mdays):
        if i >= 20:
            vol[d] = float(np.std([market[x] for x in mdays[i - 20:i]], ddof=1))
    vals = np.array([vol.get(int(d), np.nan) for d in days])
    cuts = np.nanpercentile(vals, [100 / 3, 200 / 3])
    regime = np.where(np.isnan(vals), -1, np.digitize(vals, cuts))
    year_of = days // 10000

    # simulator with the original trading settings: the book's own weights give the weighted spread, P&L gives the gross edge
    sim_results, weighted = {}, {}
    if not args.skip_simulation:
        store = BarStore(args.data_dir)
        recorded = {m: {} for m in data}
        strategies = {}
        for m, d in data.items():
            config = TradingConfig(capital=CAPITAL, rebalance_every=None, flat_overnight=False, trade_fraction=0.5,
                                   portfolio=PortfolioConfig(mode="quantile", quantile=0.1, inverse_vol=True))
            strategies[m] = ScoreStrategy(ForecastSignal(d["date"], d["symbol"], columns[m]["main"], len(store.symbols)), config)
            strategies[m].on_weights = lambda date, w, m=m: recorded[m].__setitem__(date.year * 10000 + date.month * 100 + date.day, w.copy())
        start = dt.date(args.first_year, 1, 1)
        print("simulating", len(strategies), "books over", args.first_year, "to", args.last_year, flush=True)
        sim_results = simulate_many(store.panels(store.days_before(start, WARMUP_DAYS + 5), dt.date(args.last_year, 12, 31)), strategies, SimConfig(), trade_from=start)
        n_symbols = len(store.symbols)
        for m, d in data.items():
            by_date = np.full(len(days), np.nan)
            for i, day in enumerate(days):
                w = recorded[m].get(int(day))
                if w is None:
                    continue
                a, b = np.searchsorted(d["date"], day, "left"), np.searchsorted(d["date"], day, "right")
                r = np.full(n_symbols, np.nan)
                r[d["symbol"][a:b].astype(int)] = d["excess"][a:b]
                long, short = (w > 0) & np.isfinite(r), (w < 0) & np.isfinite(r)
                if long.any() and short.any():
                    by_date[i] = 1e4 * ((w[long] * r[long]).sum() / w[long].sum() - (w[short] * r[short]).sum() / w[short].sum())
            per_day[m]["wspread_bp"] = by_date

    result = {"models": list(data), "pooled": {}, "by_year": {}, "by_regime": {}, "seeds": {}, "baseline": args.baseline, "paired": {}}
    for m in data:
        result["pooled"][m] = summarise(per_day[m], np.ones(len(days), dtype=bool))
        result["by_year"][m] = {str(y): summarise(per_day[m], year_of == y) for y in YEARS}
        result["by_regime"][m] = {name: summarise(per_day[m], regime == k) for k, name in enumerate(["low volatility", "middle", "high volatility"])}
        if len(columns[m]) > 1:
            seed_ic = {k: float(np.nanmean(day_metrics(data[m]["date"], data[m]["symbol"], v, data[m]["excess"])["ic"])) for k, v in columns[m].items() if k != "main"}
            result["seeds"][m] = seed_ic
        if args.baseline in per_day and m != args.baseline:
            for key in ("ic", "spread_bp", "auc", "combined_tail_ic", "wspread_bp"):
                if key in per_day[m]:
                    diff = per_day[m][key] - per_day[args.baseline][key]
                    paired = dict(zip(("mean", "low", "high"), block_bootstrap(diff, days)))
                    paired["years_better"] = int(sum(np.nanmean(diff[year_of == y]) > 0 for y in YEARS))
                    result["paired"].setdefault(m, {})[key] = paired

    for m, res in sim_results.items():
        if args.baseline in sim_results and m != args.baseline:
            base = sim_results[args.baseline]
            result["paired"].setdefault(m, {})["sharpe"] = sharpe_difference(
                np.array(res.pnl), np.array(base.pnl), np.array([x.year * 10000 + x.month * 100 + x.day for x in res.dates]))
        sim_days = np.array([x.year * 10000 + x.month * 100 + x.day for x in res.dates])
        gross, traded, net = np.array(res.pnl) + np.array(res.costs), np.array(res.traded_notional), np.array(res.pnl)
        sim_vol = np.array([vol.get(int(x), np.nan) for x in sim_days])
        sim_regime = np.where(np.isnan(sim_vol), -1, np.digitize(sim_vol, cuts))

        def edge(mask):
            return {"gross_edge_bp": float(1e4 * gross[mask].sum() / traded[mask].sum()), "turnover_per_day": float(traded[mask].mean() / CAPITAL),
                    "gross_return_pct": float(100 * gross[mask].sum() / CAPITAL), "net_return_pct": float(100 * net[mask].sum() / CAPITAL)}
        result["pooled"][m]["trading"] = edge(np.ones(len(sim_days), dtype=bool))
        full = compute_metrics(res, CAPITAL)
        result["pooled"][m]["trading"].update({"sharpe": full["sharpe_annualized"], "calmar": full["calmar"], "max_drawdown_pct": 100 * full["max_drawdown"] / CAPITAL})
        for y in YEARS:
            result["by_year"][m][str(y)]["trading"] = edge(sim_days // 10000 == y)
        for k, name in enumerate(["low volatility", "middle", "high volatility"]):
            result["by_regime"][m][name]["trading"] = edge(sim_regime == k)
    args.out.write_text(json.dumps(result, indent=2))
    print("done", flush=True)


if __name__ == "__main__":
    main()
