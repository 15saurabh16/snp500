"""Save each model's forecasts at the 15:30 decision time for every walk-forward year, for the Plan 2 diagnostics.

    uv run python scripts/forecasts.py tabular --dataset DIR --out DIR
    uv run python scripts/forecasts.py neural  --dataset DIR --models DIR --out DIR --model mlp|gru|transformer

Same recipes as the earlier walk-forwards: each year's model is fitted on the eight years before it (rows up to 20
December of the previous year) with settings fixed from the 2024 tuning. Tabular models: LightGBM and ridge on all
12 decision times a day, and LightGBM on the 15:30 rows only (a control). Neural models: the 15:30 rows, the tuned
epoch count, and 5 seeds whose forecasts are saved separately (seeds 0 to 2 are the earlier recipe).

Each output file has one row per stock at 15:30 of one test year: date, symbol index, forecast score(s), the
realised 1-day excess return, and the standardised label. Rows are in the same order for every model.
"""

from __future__ import annotations

from snp500.runtime import ensure_single_openmp

ensure_single_openmp()

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from snp500.dataset import HORIZONS, load_dataset
from snp500.models import Gbdt, Ridge

D1 = HORIZONS.index("d1")
YEARS = range(2018, 2025)


def tabular(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = [np.load(Path(args.dataset) / f"{y}.npz") for y in range(2010, 2025)]
    x = np.concatenate([p["x"] for p in parts])
    date = np.concatenate([p["date"] for p in parts])
    symbol = np.concatenate([p["symbol"] for p in parts])
    daily = np.concatenate([p["daily"] for p in parts])
    z = np.concatenate([p["z"][:, D1] for p in parts])
    excess = np.concatenate([p["excess"][:, D1] for p in parts])
    del parts
    for year in YEARS:
        lo = np.searchsorted(date, (year - 8) * 10000 + 101, side="left")
        hi = np.searchsorted(date, (year - 1) * 10000 + 1220, side="right")
        test = np.flatnonzero((date >= year * 10000 + 101) & (date <= year * 10000 + 1231) & daily)
        train = np.flatnonzero(np.isfinite(z[lo:hi])) + lo
        scores = {
            "lightgbm": Gbdt().fit(x[train], z[train], rounds=15).predict(x[test]),
            "lightgbm_1530": Gbdt().fit(x[train[daily[train]]], z[train[daily[train]]], rounds=15).predict(x[test]),
            "ridge": Ridge(0.1).fit(x[train], z[train].astype(np.float64)).predict(x[test]),
        }
        for name, score in scores.items():
            np.savez(out / f"{name}_{year}.npz", date=date[test], symbol=symbol[test], score=score.astype(np.float32)[:, None], excess=excess[test], z=z[test])
        print(f"{year}: {len(test):,} test rows, trained on {len(train):,} rows ({int(daily[train].sum()):,} at 15:30)", flush=True)


def neural(args) -> None:
    from snp500.deep import DeepModel, to_groups

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tuned = DeepModel.load(Path(args.models) / f"{args.model}.pt")
    config = replace(tuned.config, seeds=5)
    print(f"{args.model}: {config.encoder}, cross attention {config.cross_attention}, {tuned.best_epoch} epochs, 5 seeds", flush=True)
    for year in YEARS:
        target = out / f"{args.model}_{year}.npz"
        if target.exists():
            print(f"{year}: already done", flush=True)
            continue
        train = load_dataset(args.dataset, list(range(year - 8, year)), sequences=True)
        keep = train["date"] <= (year - 1) * 10000 + 1220
        train_groups = to_groups({k: v[keep] for k, v in train.items()}, True)
        del train
        model = DeepModel(config).fit(train_groups, None, fixed_epochs=tuned.best_epoch)
        del train_groups
        test = load_dataset(args.dataset, [year], sequences=True)
        groups = to_groups(test, True)
        scores = np.stack([model._predict_groups(net, groups)[groups["mask"]] for net in model.nets], axis=1)
        np.savez(target, date=test["date"], symbol=test["symbol"], score=scores.astype(np.float32), excess=test["excess"][:, D1], z=test["z"][:, D1])
        print(f"{year}: {len(test['date']):,} test rows, {scores.shape[1]} seeds", flush=True)
        import torch

        del model
        torch.mps.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("tabular", "neural"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--models", type=Path)
        p.add_argument("--model", choices=["mlp", "gru", "transformer"])
    args = parser.parse_args()
    {"tabular": tabular, "neural": neural}[args.command](args)
