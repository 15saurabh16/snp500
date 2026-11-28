"""Train the transformer variants on every decision time of the day, and compare them with the
versions trained on the 15:30 rows only.

    uv run python scripts/deep_all_times.py fit  --variant transformer_all --dataset DIR --models DIR
    uv run python scripts/deep_all_times.py eval --dataset DIR --data-dir DIR --models DIR

The dataset must have been built with `snp500 build-dataset --sequences-at all`. Validation uses
the 2024 rows at 15:30, as for the earlier models, so the epoch choice is comparable.
"""

from __future__ import annotations

from snp500.runtime import ensure_single_openmp

ensure_single_openmp()

import argparse
import datetime as dt
import json
from dataclasses import replace
from pathlib import Path

from snp500.baselines import ScoreStrategy, TradingConfig
from snp500.data import BarStore
from snp500.dataset import WARMUP_DAYS, load_dataset
from snp500.deep import DeepConfig, DeepModel, GroupStore, to_groups
from snp500.metrics import compute_metrics
from snp500.models import ModelSignal
from snp500.portfolio import PortfolioConfig
from snp500.sim import SimConfig, simulate_many

TRAIN_YEARS = list(range(2010, 2024))
TUNE_YEAR = 2024
PURGE_AFTER = 20231220
CAPITAL = 10_000_000

VARIANTS = {
    "transformer_all": DeepConfig(encoder="transformer"),
    "transformer_cross_all": DeepConfig(encoder="transformer", cross_attention=True),
}
COMPARE = {
    "transformer (15:30 only)": "transformer.pt",
    "transformer + cross-stock attention (15:30 only)": "transformer_cross.pt",
    "transformer (all 12 times)": "transformer_all.pt",
    "transformer + cross-stock attention (all 12 times)": "transformer_cross_all.pt",
}
SETTINGS = {"quantile": dict(mode="quantile", quantile=0.1), "rank": dict(mode="rank")}


def fit(args) -> None:
    models = Path(args.models)
    train = GroupStore(args.dataset, TRAIN_YEARS, last_date=PURGE_AFTER)
    valid = to_groups(load_dataset(args.dataset, [TUNE_YEAR], sequences=True), True)
    config = replace(VARIANTS[args.variant], epochs=args.epochs, seeds=args.seeds)
    print(f"{args.variant}: {len(train):,} training cross-sections, {len(valid['ids'])} validation, "
          f"{config.epochs} epochs x {config.seeds} seeds", flush=True)
    model = DeepModel(config).fit(train, valid, verbose=True, checkpoint=models / f"{args.variant}.pt")
    model.save(models / f"{args.variant}.pt")
    print(f"{args.variant}: done, mean best epoch {model.best_epoch}", flush=True)


def evaluate(args) -> None:
    models = Path(args.models)
    available = {name: DeepModel.load(models / file) for name, file in COMPARE.items() if (models / file).exists()}
    at_1530 = to_groups(load_dataset(args.dataset, [TUNE_YEAR], sequences=True), True)
    at_every_time = to_groups(load_dataset(args.dataset, [TUNE_YEAR], sequences="all"), True)
    rows = {name: {} for name in available}
    for name, model in available.items():
        rows[name]["ic_1530"] = float(model._score(model.predict_groups(at_1530), at_1530))
        rows[name]["ic_all_times"] = float(model._score(model.predict_groups(at_every_time), at_every_time))
        print(f"{name:52} IC at 15:30 {rows[name]['ic_1530']:+.4f}   IC at all 12 times {rows[name]['ic_all_times']:+.4f}", flush=True)
    del at_every_time

    strategies = {}
    for name, model in available.items():
        for label, portfolio in SETTINGS.items():
            config = TradingConfig(capital=CAPITAL, portfolio=PortfolioConfig(**portfolio), rebalance_every=None,
                                   flat_overnight=False, trade_fraction=0.5)
            strategies[f"{name} | {label}"] = ScoreStrategy(ModelSignal(model), config)
    store = BarStore(args.data_dir)
    start = dt.date(TUNE_YEAR, 1, 1)
    results = simulate_many(
        store.panels(store.days_before(start, WARMUP_DAYS + 5), dt.date(TUNE_YEAR, 12, 31)), strategies, SimConfig(), trade_from=start
    )
    print(f"\n{'strategy':70}{'sharpe':>7}{'net %':>7}{'turn/day':>9}{'maxDD %':>8}")
    for key, result in results.items():
        name, label = key.split(" | ")
        m = compute_metrics(result, CAPITAL)
        rows[name][label] = {"sharpe": m["sharpe_annualized"], "return_pct": 100 * m["return_on_capital"],
                             "turnover": m["turnover_per_day"], "max_drawdown_pct": 100 * m["max_drawdown"] / CAPITAL}
        print(f"{key:70}{m['sharpe_annualized']:>7.2f}{100 * m['return_on_capital']:>7.1f}{m['turnover_per_day']:>9.2f}"
              f"{100 * m['max_drawdown'] / CAPITAL:>8.1f}", flush=True)
    (models / "all_times_results.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fit")
    p.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--seeds", type=int, default=3)
    p = sub.add_parser("eval")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    args = parser.parse_args()
    {"fit": fit, "eval": evaluate}[args.command](args)
