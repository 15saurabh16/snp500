"""LightGBM with the extra feature blocks, in the 2018-2023 walk-forward.

    uv run python scripts/feature_tests_lgb.py --sets z h zh zhm

Squared error with the settings tuned on 2024 (15 leaves, 8,000 rows per leaf, 300 trees), trained on all 12 decision times
over the eight years before each test year (rows up to 20 December of the previous year), scored at 15:30. The control, the
standard 61 features with the same settings and rows, is the existing lgb_tuned_mse forecast. Sets: z = + cross-sectional
magnitude, h = + own-history z-score, zh = both, zhm = both plus missing-value flags for features that have any in the training rows.
Forecasts are saved as lgbf_<set>_<year>.npz.
"""

from __future__ import annotations

from snp500.runtime import ensure_single_openmp

ensure_single_openmp()

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np

from snp500.dataset import HORIZONS
from snp500.features import FEATURES, RANKED
from snp500.models import Gbdt
from build_leadlag import LEAD_NAMES
from build_peers import CLUSTER_NAMES, PEER_NAMES

D1 = HORIZONS.index("d1")
LEAVES, MIN_DATA, TREES = 15, 8000, 300

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=Path, default=Path("/tmp/snp500_data/dataset"))
parser.add_argument("--extras", type=Path, default=Path("/tmp/snp500_data/dataset_extras"))
parser.add_argument("--out", type=Path, default=Path("/tmp/snp500_data/forecasts"))
parser.add_argument("--sets", nargs="*", default=["z", "h", "zh", "zhm"], choices=["z", "h", "zh", "zhm", "p", "c", "pc", "l"])
parser.add_argument("--lead", type=Path, default=Path("/tmp/snp500_data/dataset_lead"))
parser.add_argument("--peers", type=Path, default=Path("/tmp/snp500_data/dataset_peers"))
parser.add_argument("--years", type=int, nargs="*", default=list(range(2018, 2024)))
args = parser.parse_args()

years = range(min(args.years) - 8, max(args.years) + 1)
base = [np.load(args.dataset / f"{y}.npz") for y in years]
extra = [np.load(args.extras / f"{y}.npz") for y in years]
for b, e, y in zip(base, extra, years):
    assert all(np.array_equal(b[k], e[k]) for k in ("date", "bar", "symbol")), f"{y}: rows differ"
x = np.concatenate([b["x"] for b in base])
date, symbol, daily = (np.concatenate([b[k] for b in base]) for k in ("date", "symbol", "daily"))
z = np.concatenate([b["z"][:, D1] for b in base])
excess = np.concatenate([b["excess"][:, D1] for b in base])
xz, xh, miss = (np.concatenate([e[k] for e in extra]) for k in ("xz", "xh", "miss"))
peer = cluster = None
if any(set(name) & {"p", "c"} for name in args.sets):
    related = [np.load(args.peers / f"{y}.npz") for y in years]
    for b, q, y in zip(base, related, years):
        assert all(np.array_equal(b[k], q[k]) for k in ("date", "bar", "symbol")), f"{y}: peer rows differ"
    peer, cluster = (np.concatenate([q[k] for q in related]) for k in ("peer", "cluster"))
lead = None
if any("l" in name for name in args.sets):
    related = [np.load(args.lead / f"{y}.npz") for y in years]
    for b, q, y in zip(base, related, years):
        assert all(np.array_equal(b[k], q[k]) for k in ("date", "bar", "symbol")), f"{y}: lead-lag rows differ"
    lead = np.concatenate([q["lead"] for q in related])
del base, extra
args.out.mkdir(parents=True, exist_ok=True)
for name in args.sets:
    for year in args.years:
        target = args.out / f"lgbf_{name}_{year}.npz"
        if target.exists():
            continue
        lo = np.searchsorted(date, (year - 8) * 10000 + 101, side="left")
        hi = np.searchsorted(date, (year - 1) * 10000 + 1220, side="right")
        rows = np.flatnonzero(np.isfinite(z[lo:hi])) + lo
        test = np.flatnonzero((date >= year * 10000 + 101) & (date <= year * 10000 + 1231) & daily)
        columns, names = [x], list(FEATURES)
        if "l" in name:
            columns.append(lead); names += list(LEAD_NAMES)
        if "p" in name:
            columns.append(peer); names += list(PEER_NAMES)
        if "c" in name:
            columns.append(cluster); names += list(CLUSTER_NAMES)
        if "z" in name:
            columns.append(xz); names += [f"z_{f}" for f in RANKED]
        if "h" in name:
            columns.append(xh); names += [f"h_{f}" for f in RANKED]
        flagged = np.flatnonzero(miss[rows].any(axis=0)) if name.endswith("m") else np.array([], dtype=int)
        if flagged.size:
            columns.append(miss[:, flagged]); names += [f"missing_{RANKED[j]}" for j in flagged]

        def matrix(index):
            return np.concatenate([c[index].astype(np.float32) for c in columns], axis=1)

        params = Gbdt(objective="regression", num_leaves=LEAVES, min_data_in_leaf=MIN_DATA).params
        booster = lgb.train(params, lgb.Dataset(matrix(rows), z[rows], feature_name=names, free_raw_data=False), num_boost_round=TREES)
        score = booster.predict(matrix(test))
        np.savez(target, date=date[test], symbol=symbol[test], score=score.astype(np.float32)[:, None], excess=excess[test], z=z[test])
        print(f"{name} {year}: {len(names)} features, {len(rows):,} training rows", flush=True)
