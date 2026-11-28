"""Peer and cluster features, row-aligned with the existing dataset.

    uv run python scripts/build_peers.py --data-dir DIR --out-dir DIR [--start 2010-01-01 --end 2024-12-31]

Every 21 sessions the stocks' relations are re-estimated from the last 120 completed sessions only: daily returns with the
equal-weight market removed (each stock's own beta to it), standardised, and correlated. From that matrix:
  peers     each stock's 10 most correlated stocks (positive correlations only), weighted by correlation;
  clusters  average-linkage clustering of 1 - correlation into 30 groups.
Between re-estimates the peers and clusters are fixed, so no information from a day's own session or later is used.

For every row (stock at a decision time) the blocks are, each ranked across the stocks at that moment into (-0.5, 0.5):
  peer     [peer return since the prior close, 1 day, 5 days, 20 days]; [stock minus peer, same four]; mean correlation with its peers.
  cluster  [cluster return since the prior close, 1, 5, 20 days] (leaving the stock itself out); [stock minus cluster, same four];
           dispersion (standard deviation) of the cluster's returns since the prior close.
The 1, 5 and 20 day returns end at the prior close. Missing values rank to 0.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from snp500.data import BarStore
from snp500.dataset import SAMPLE_BARS, WARMUP_DAYS
from snp500.history import History
from snp500.models import MIN_CROSS_SECTION

WINDOW, REFRESH, K_PEERS, N_CLUSTERS, MIN_SHARE = 120, 21, 10, 30, 0.8
HORIZONS = (1, 5, 20)
PEER_NAMES = ["peer_ret_today", "peer_ret_1d", "peer_ret_5d", "peer_ret_20d", "vs_peer_today", "vs_peer_1d", "vs_peer_5d", "vs_peer_20d", "peer_corr"]
CLUSTER_NAMES = ["cluster_ret_today", "cluster_ret_1d", "cluster_ret_5d", "cluster_ret_20d", "vs_cluster_today", "vs_cluster_1d", "vs_cluster_5d", "vs_cluster_20d", "cluster_dispersion"]


def estimate_relations(closes: np.ndarray):
    """closes: (WINDOW + 1, n) completed sessions, split-adjusted. Returns peer weights (n, n), peer mean correlation, cluster labels (0 = none)."""
    n = closes.shape[1]
    with np.errstate(all="ignore"):
        r = closes[1:] / closes[:-1] - 1
    finite = np.isfinite(r)
    ok = finite.mean(axis=0) >= MIN_SHARE
    market = np.nanmean(np.where(ok, r, np.nan), axis=1)
    x = np.where(finite, r, np.nan)
    with np.errstate(all="ignore"):
        m_c = market - np.nanmean(market)
        x_c = x - np.nanmean(x, axis=0)
        beta = np.nansum(x_c * m_c[:, None], axis=0) / np.nansum(np.where(finite, m_c[:, None] ** 2, 0.0), axis=0)
        resid = x - beta * market[:, None]
        z = (resid - np.nanmean(resid, axis=0)) / np.nanstd(resid, axis=0)
    z = np.nan_to_num(z)
    z[:, ~ok] = 0.0
    corr = z.T @ z / z.shape[0]
    corr[~ok, :] = -np.inf
    corr[:, ~ok] = -np.inf
    np.fill_diagonal(corr, -np.inf)
    weights = np.zeros((n, n), dtype=np.float32)
    top = np.argpartition(-corr, K_PEERS, axis=1)[:, :K_PEERS]
    rows = np.arange(n)[:, None]
    values = corr[rows, top]
    keep = np.isfinite(values) & (values > 0)
    weights[np.broadcast_to(rows, top.shape)[keep], top[keep]] = values[keep]
    count = keep.sum(axis=1)
    peer_corr = np.where(count > 0, np.where(keep, values, 0.0).sum(axis=1) / np.maximum(count, 1), np.nan)
    labels = np.zeros(n, dtype=np.int32)
    idx = np.flatnonzero(ok)
    if len(idx) > N_CLUSTERS:
        sub = np.clip(1.0 - corr[np.ix_(idx, idx)], 0.0, 2.0)
        np.fill_diagonal(sub, 0.0)
        labels[idx] = fcluster(linkage(squareform((sub + sub.T) / 2, checks=False), "average"), N_CLUSTERS, criterion="maxclust")
    return weights, peer_corr, labels


def peer_average(weights: np.ndarray, x: np.ndarray) -> np.ndarray:
    ok = np.isfinite(x)
    with np.errstate(all="ignore"):
        out = (weights @ np.where(ok, x, 0.0)) / (np.abs(weights) @ ok.astype(np.float32))
    return np.where(np.isfinite(out), out, np.nan)


def cluster_stats(labels: np.ndarray, x: np.ndarray):
    """Leave-one-out cluster mean of x, and the cluster's standard deviation of x. Stocks without a cluster get NaN."""
    ok = np.isfinite(x) & (labels > 0)
    size = np.bincount(labels, weights=ok, minlength=labels.max() + 1)
    total = np.bincount(labels, weights=np.where(ok, x, 0.0), minlength=labels.max() + 1)
    square = np.bincount(labels, weights=np.where(ok, x, 0.0) ** 2, minlength=labels.max() + 1)
    with np.errstate(all="ignore"):
        others = size[labels] - ok
        loo = (total[labels] - np.where(ok, x, 0.0)) / others
        std = np.sqrt(np.maximum(square / size - (total / size) ** 2, 0.0))[labels]
    loo = np.where((labels > 0) & (others > 0), loo, np.nan)
    return loo, np.where((labels > 0) & (size[labels] > 1), std, np.nan)


def rank_columns(values: np.ndarray) -> np.ndarray:
    """Cross-sectional ranks in (-0.5, 0.5) per column, missing = 0 (same rule as the standard features)."""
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
    relations, since = None, 0
    year_rows: dict[int, list] = {}
    for panel in store.panels(all_dates[first], args.end):
        history.start_day(panel)
        emit = panel.date >= args.start and len(history) >= WARMUP_DAYS
        if emit:
            if relations is None or since >= REFRESH:
                relations, since = estimate_relations(history.series("close", WINDOW + 1)), 0
            since += 1
            weights, peer_corr, labels = relations
            closes = history.series("close", max(HORIZONS) + 1)
            with np.errstate(all="ignore"):
                completed = [closes[-1] / closes[-1 - k] - 1 for k in HORIZONS]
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
            series = [today] + completed
            peer = [peer_average(weights, v) for v in series]
            loo, dispersion = zip(*[cluster_stats(labels, v) for v in series])
            peer_block = np.column_stack(peer + [v - p for v, p in zip(series, peer)] + [peer_corr])
            cluster_block = np.column_stack(list(loo) + [v - c for v, c in zip(series, loo)] + [dispersion[0]])
            idx = np.flatnonzero(members)
            year_rows.setdefault(panel.date.year, []).append((
                np.full(idx.size, panel.date.year * 10000 + panel.date.month * 100 + panel.date.day, dtype=np.int32), np.full(idx.size, t, dtype=np.int16), idx.astype(np.int16),
                rank_columns(peer_block[idx]).astype(np.float16), rank_columns(cluster_block[idx]).astype(np.float16)))
        history.end_day(panel)
    for year, parts in sorted(year_rows.items()):
        date, bar, symbol, peer, cluster = (np.concatenate(col) for col in zip(*parts))
        np.savez(args.out_dir / f"{year}.npz", date=date, bar=bar, symbol=symbol, peer=peer, cluster=cluster)
        print(f"{year}: {len(date):,} rows", flush=True)


if __name__ == "__main__":
    main()
