"""Plan 2, phase 2: does a loss aimed at the tails improve the forecasts? Saves 15:30 forecasts for diagnostics.py.

    uv run python scripts/loss_tests.py neural   --dataset DIR --models DIR --out DIR --loss pairwise [--years 2018 2019] [--epochs 10]
    uv run python scripts/loss_tests.py lightgbm --dataset DIR --out DIR [--years 2018]

Both walk forward over 2018-2024, one refit a year, scored on that year's 15:30 rows (same rows as forecasts.py).

Neural: the tuned MLP with only the loss changed (see DeepConfig.loss for the options; the inverse-volatility
loss reads the saved 20-day volatilities from scripts/daily_vol.py). A year's model trains on the eight years before it except the
last one (rows up to 20 December two years back); that last year is the validation set, and each seed keeps its
best epoch by validation rank correlation. Every loss, squared error included, goes through this one protocol,
so the squared-error run here, not the earlier fixed-epoch forecasts, is the control.

LightGBM: the same training window and parameters as the earlier walk-forward (rows up to 20 December of the
previous year, all 12 decision times), with 150 trees scored at 15, 50 and 150 trees (files that already exist are left as they are).
"""

from __future__ import annotations

from snp500.runtime import ensure_single_openmp

ensure_single_openmp()

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from snp500.dataset import HORIZONS
from snp500.features import FEATURES
from snp500.models import Gbdt

D1 = HORIZONS.index("d1")
ALL_YEARS = list(range(2018, 2025))
TREES = (15, 50, 150)


def neural(args) -> None:
    import torch

    from snp500.dataset import load_dataset
    from snp500.deep import DeepModel, to_groups

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tuned = DeepModel.load(Path(args.models) / "mlp.pt")
    config = replace(tuned.config, loss=args.loss, epochs=args.epochs, seeds=args.seeds, outputs=5 if args.loss == "quantile_class" else 0)
    overrides = {k: v for k, v in (("hidden", args.hidden), ("dropout", args.dropout), ("lr", args.lr), ("weight_decay", args.weight_decay)) if v is not None}
    config = replace(config, **overrides)
    if overrides:
        print("hyperparameter overrides:", overrides, flush=True)
    daily_vol = np.load(args.vol)
    print(f"mlp, loss {args.loss}, {args.epochs} epochs, {args.seeds} seeds, epoch chosen per seed on the validation year", flush=True)

    def groups_of(data: dict, keep=None):
        data = {k: (v if keep is None else v[keep]) for k, v in data.items() if k != "sequence"}
        data["vol"] = daily_vol["vol"][np.searchsorted(daily_vol["date"], data["date"]), data["symbol"]]
        return to_groups(data, False)

    for year in args.years:
        target = out / f"mlp_{args.tag}{args.loss}_{year}.npz"
        if target.exists():
            print(f"{year}: already done", flush=True)
            continue
        train = load_dataset(args.dataset, list(range(year - 8, year - 1)), sequences=True)
        train_groups = groups_of(train, train["date"] <= (year - 2) * 10000 + 1220)
        valid_groups = groups_of(load_dataset(args.dataset, [year - 1], sequences=True))
        del train
        model = DeepModel(config).fit(train_groups, valid_groups)
        del train_groups, valid_groups
        test = load_dataset(args.dataset, [year], sequences=True)
        groups = groups_of(test)
        scores = np.stack([model._predict_groups(net, groups)[groups["mask"]] for net in model.nets], axis=1)
        np.savez(target, date=test["date"], symbol=test["symbol"], score=scores.astype(np.float32), excess=test["excess"][:, D1],
                 z=test["z"][:, D1], best_epochs=np.array(model.best_epochs))
        print(f"{year}: {len(test['date']):,} test rows, best epochs per seed {model.best_epochs}", flush=True)
        del model
        torch.mps.empty_cache()


def within_group_fraction(key: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each row's position in its cross-section, in (0, 1) from the lowest label up, and the section sizes."""
    gid = np.concatenate([[0], np.cumsum(np.diff(key) != 0)])
    counts = np.bincount(gid)
    starts = np.cumsum(counts) - counts
    rank = np.empty(len(z), dtype=np.int64)
    rank[np.lexsort((z, gid))] = np.arange(len(z)) - np.repeat(starts, counts)
    return (rank + 0.5) / np.repeat(counts, counts), counts


def load_tabular(dataset: Path):
    """All rows 2010-2024: features, date, symbol, 15:30 flag, within-day key, standardised and raw 1-day labels."""
    parts = [np.load(Path(dataset) / f"{y}.npz") for y in range(2010, 2025)]
    x = np.concatenate([p["x"] for p in parts])
    date, symbol, daily, bar = (np.concatenate([p[k] for p in parts]) for k in ("date", "symbol", "daily", "bar"))
    z = np.concatenate([p["z"][:, D1] for p in parts])
    excess = np.concatenate([p["excess"][:, D1] for p in parts])
    return x, date, symbol, daily, date.astype(np.int64) * 1000 + bar, z, excess


def huber(args) -> None:
    """LightGBM with the Huber objective at the earlier settings, for three thresholds (in standardised-label units)."""
    import lightgbm as lgb

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    x, date, symbol, daily, key, z, excess = load_tabular(args.dataset)
    for year in args.years:
        lo = np.searchsorted(date, (year - 8) * 10000 + 101, side="left")
        hi = np.searchsorted(date, (year - 1) * 10000 + 1220, side="right")
        rows = np.flatnonzero(np.isfinite(z[lo:hi])) + lo
        test = np.flatnonzero((date >= year * 10000 + 101) & (date <= year * 10000 + 1231) & daily)
        for alpha, tag in ((0.5, "05"), (1.0, "1"), (2.0, "2")):
            booster = lgb.train(Gbdt(objective="huber", alpha=alpha).params, lgb.Dataset(x[rows], z[rows], feature_name=FEATURES, free_raw_data=False), num_boost_round=max(TREES))
            for n in TREES:
                np.savez(out / f"lgb_huber{tag}_t{n}_{year}.npz", date=date[test], symbol=symbol[test], score=booster.predict(x[test], num_iteration=n).astype(np.float32)[:, None],
                         excess=excess[test], z=z[test])
        print(f"{year}: huber done", flush=True)


def lightgbm(args) -> None:
    import lightgbm as lgb

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    x, date, symbol, daily, key, z, excess = load_tabular(args.dataset)

    def train(objective: str, label: np.ndarray, rows: np.ndarray, groups=None):
        params = Gbdt(objective=objective).params
        data = lgb.Dataset(x[rows], label, group=groups, feature_name=FEATURES, free_raw_data=False)
        return lgb.train(params, data, num_boost_round=max(TREES))

    for year in args.years:
        if all((out / f"lgb_{name}_t{n}_{year}.npz").exists() for name in ("mse", "binary", "lambdarank") for n in TREES):
            print(f"{year}: already done", flush=True)
            continue
        lo = np.searchsorted(date, (year - 8) * 10000 + 101, side="left")
        hi = np.searchsorted(date, (year - 1) * 10000 + 1220, side="right")
        rows = np.flatnonzero(np.isfinite(z[lo:hi])) + lo
        test = np.flatnonzero((date >= year * 10000 + 101) & (date <= year * 10000 + 1231) & daily)
        fraction, counts = within_group_fraction(key[rows], z[rows])
        label = z[rows]
        top, bottom = fraction >= 0.9, fraction < 0.1
        grade = np.minimum((fraction * 5).astype(int), 4)
        scores = {}
        mse = train("regression", label, rows)
        top_model, bottom_model = train("binary", top.astype(np.float32), rows), train("binary", bottom.astype(np.float32), rows)
        up, down = train("lambdarank", grade, rows, counts), train("lambdarank", 4 - grade, rows, counts)
        for n in TREES:
            scores[f"mse_t{n}"] = mse.predict(x[test], num_iteration=n)
            scores[f"binary_t{n}"] = top_model.predict(x[test], num_iteration=n) - bottom_model.predict(x[test], num_iteration=n)
            scores[f"lambdarank_t{n}"] = up.predict(x[test], num_iteration=n) - down.predict(x[test], num_iteration=n)
        for name, score in scores.items():
            if (out / f"lgb_{name}_{year}.npz").exists():
                continue
            np.savez(out / f"lgb_{name}_{year}.npz", date=date[test], symbol=symbol[test], score=score.astype(np.float32)[:, None], excess=excess[test], z=z[test])
        print(f"{year}: {len(test):,} test rows, trained on {len(rows):,} rows in {len(counts):,} cross-sections", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("neural", "lightgbm", "huber"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--years", type=int, nargs="*", default=ALL_YEARS)
        if name == "neural":
            p.add_argument("--models", type=Path, required=True)
            p.add_argument("--vol", type=Path, default=Path("/tmp/snp500_data/vol_20d.npz"))
            p.add_argument("--loss", required=True, choices=["mse", "huber", "pairwise", "pairwise_gap", "pairwise_gap_ivol", "tail_class",
                                                             "quantile_class", "rank_corr", "tail_weighted"])
            p.add_argument("--epochs", type=int, default=10)
            p.add_argument("--hidden", type=int)
            p.add_argument("--dropout", type=float)
            p.add_argument("--lr", type=float)
            p.add_argument("--weight-decay", type=float)
            p.add_argument("--tag", default="", help="prefix for the output file names, e.g. tuned_")
            p.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    {"neural": neural, "lightgbm": lightgbm, "huber": huber}[args.command](args)
