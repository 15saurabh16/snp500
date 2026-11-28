"""Tune LightGBM for the tail objectives (the binary_gap_ivol objective is a tree analogue of the gap- and inverse-volatility-weighted pairwise loss) on 2024 only, then check on 2018-2023.

    uv run python scripts/tune_tail.py tune  --dataset DIR --models DIR
    uv run python scripts/tune_tail.py check --dataset DIR --models DIR --out DIR

Squared error, the binary top/bottom pair and two-sided LambdaRank all go through the same grid (leaves, minimum rows
per leaf, number of trees), fitted on 2016 to 20 December 2023 and scored on the 2024 rows at 15:30. The choice for each
objective is its highest 2024 AUC (top 10% against bottom 10% of the forecast), not a trading result. `check` refits
the three chosen configurations in the 2018-2023 walk-forward (eight-year windows, as in the earlier checks) and saves
forecasts named lgb_tuned_<objective>_<year>.npz for diagnostics.py.
"""

from __future__ import annotations

from snp500.runtime import ensure_single_openmp

ensure_single_openmp()

import argparse
import itertools
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from diagnostics import day_metrics
from loss_tests import load_tabular, within_group_fraction
from snp500.features import FEATURES
from snp500.models import Gbdt

LEAVES, MIN_DATA, TREES = (15, 31, 63), (2000, 8000), (150, 300, 600)
OBJECTIVES = ("mse", "binary", "lambdarank", "binary_gap_ivol")
HUBER = {"huber05": 0.5, "huber1": 1.0, "huber2": 2.0}


def gap_weights(z, fraction, counts, vol, tail):
    """Row weights that mimic the gap- and inverse-volatility-weighted pairwise loss with a binary tail model.

    A tail stock's pairs against the rest have an average gap of its distance from the rest's mean, and a rest stock's pairs
    against the tail, its distance from the tail's mean. The tail stock is also scaled by its inverse volatility (mean 1 each day).
    """
    gid = np.repeat(np.arange(len(counts)), counts)
    in_tail = fraction >= 0.9 if tail == "top" else fraction < 0.1
    inverse = np.where(np.isfinite(vol) & (vol > 0), 1.0 / np.where(vol > 0, vol, 1.0), np.nan)
    day_mean = np.bincount(gid, weights=np.nan_to_num(inverse), minlength=len(counts)) / np.maximum(np.bincount(gid, weights=np.isfinite(inverse), minlength=len(counts)), 1)
    inverse = np.where(np.isfinite(inverse), inverse, day_mean[gid]) / np.maximum(day_mean[gid], 1e-12)

    def mean_by_group(mask):
        return np.bincount(gid, weights=z * mask, minlength=len(counts)) / np.maximum(np.bincount(gid, weights=mask, minlength=len(counts)), 1)

    tail_mean, rest_mean = mean_by_group(in_tail)[gid], mean_by_group(~in_tail)[gid]
    gap = np.abs(np.where(in_tail, z - rest_mean, tail_mean - z))
    return np.where(in_tail, gap * inverse, gap).astype(np.float32)


def fit_objective(objective, x, z, key, rows, leaves, min_data, rounds, vol=None):
    """Returns a function scoring features with the first n trees. `vol` is each row's 20-day volatility (full length)."""
    fraction, counts = within_group_fraction(key[rows], z[rows])
    grade = np.minimum((fraction * 5).astype(int), 4)

    def train(kind, label, groups=None, weight=None, **extra):
        params = Gbdt(objective=kind, num_leaves=leaves, min_data_in_leaf=min_data, **extra).params
        return lgb.train(params, lgb.Dataset(x[rows], label, weight=weight, group=groups, feature_name=FEATURES, free_raw_data=False), num_boost_round=rounds)

    if objective in HUBER:
        model = train("huber", z[rows], alpha=HUBER[objective])
        return lambda features, n: model.predict(features, num_iteration=n)
    if objective == "mse":
        model = train("regression", z[rows])
        return lambda features, n: model.predict(features, num_iteration=n)
    if objective == "binary_gap_ivol":
        zr, vr = z[rows], vol[rows]
        up = train("binary", (fraction >= 0.9).astype(np.float32), weight=gap_weights(zr, fraction, counts, vr, "top"))
        down = train("binary", (fraction < 0.1).astype(np.float32), weight=gap_weights(zr, fraction, counts, vr, "bottom"))
    elif objective == "binary":
        up, down = train("binary", (fraction >= 0.9).astype(np.float32)), train("binary", (fraction < 0.1).astype(np.float32))
    else:
        up, down = train("lambdarank", grade, counts), train("lambdarank", 4 - grade, counts)
    return lambda features, n: up.predict(features, num_iteration=n) - down.predict(features, num_iteration=n)


def row_volatility(date, symbol, path="/tmp/snp500_data/vol_20d.npz"):
    v = np.load(path)
    return v["vol"][np.searchsorted(v["date"], date), symbol]


def tune(args) -> None:
    x, date, symbol, daily, key, z, excess = load_tabular(args.dataset)
    vol = row_volatility(date, symbol)
    lo = np.searchsorted(date, 20160101, side="left")
    hi = np.searchsorted(date, 20231220, side="right")
    rows = np.flatnonzero(np.isfinite(z[lo:hi])) + lo
    test = np.flatnonzero((date >= 20240101) & daily)
    results, started = {}, time.time()
    objectives = tuple(args.objectives)
    for leaves, min_data in itertools.product(LEAVES, MIN_DATA):
        for objective in objectives:
            score_fn = fit_objective(objective, x, z, key, rows, leaves, min_data, max(TREES), vol)
            for n in TREES:
                m = day_metrics(date[test], symbol[test], score_fn(x[test], n), excess[test])
                results[f"{objective}|{leaves}|{min_data}|{n}"] = {"auc": float(np.nanmean(m["auc"])), "ic": float(np.nanmean(m["ic"]))}
        print(f"leaves {leaves} min rows {min_data} done ({(time.time() - started) / 60:.1f} min)", flush=True)
        (args.models / args.file).write_text(json.dumps({"grid": results}, indent=2))
    best = {o: max((k for k in results if k.startswith(o + "|")), key=lambda k: results[k]["auc"]) for o in objectives}
    (args.models / args.file).write_text(json.dumps({"grid": results, "best": best}, indent=2))
    for o in objectives:
        ranked = sorted((k for k in results if k.startswith(o + "|")), key=lambda k: -results[k]["auc"])
        print(f"\n{o}: top 5 by 2024 AUC (of {len(ranked)}); median AUC {np.median([results[k]['auc'] for k in ranked]):.4f}")
        for k in ranked[:5]:
            print(f"  {k:24} AUC {results[k]['auc']:.4f}  IC {results[k]['ic']:.4f}")
    print("done", flush=True)


def check(args) -> None:
    best = json.loads((args.models / args.file).read_text())["best"]
    print("chosen:", best, flush=True)
    x, date, symbol, daily, key, z, excess = load_tabular(args.dataset)
    vol = row_volatility(date, symbol)
    args.out.mkdir(parents=True, exist_ok=True)
    for year in range(2018, 2024):
        lo = np.searchsorted(date, (year - 8) * 10000 + 101, side="left")
        hi = np.searchsorted(date, (year - 1) * 10000 + 1220, side="right")
        rows = np.flatnonzero(np.isfinite(z[lo:hi])) + lo
        test = np.flatnonzero((date >= year * 10000 + 101) & (date <= year * 10000 + 1231) & daily)
        for objective, config in best.items():
            _, leaves, min_data, trees = config.split("|")
            score = fit_objective(objective, x, z, key, rows, int(leaves), int(min_data), int(trees), vol)(x[test], int(trees))
            np.savez(args.out / f"lgb_tuned_{objective}_{year}.npz", date=date[test], symbol=symbol[test], score=score.astype(np.float32)[:, None], excess=excess[test], z=z[test])
        print(f"{year} done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("tune", "check"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--models", type=Path, required=True)
        p.add_argument("--file", default="tune_tail.json", help="results file in --models")
        p.add_argument("--objectives", nargs="*", default=list(OBJECTIVES))
        if name == "check":
            p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"tune": tune, "check": check}[args.command](args)
