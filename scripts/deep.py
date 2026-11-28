"""Train the neural models and compare them with ridge and GBDT on the tuning year.

    uv run python scripts/deep.py fit   --dataset DIR --models DIR
    uv run python scripts/deep.py trade --data-dir DIR --models DIR

All networks predict 1-day and 5-day excess returns at the once-a-day decision bar and are
compared on the same rows: rank correlation with the realised 1-day return in TUNE_YEAR.
"""

from __future__ import annotations

from snp500.runtime import ensure_single_openmp

ensure_single_openmp()

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np

from snp500.baselines import ScoreStrategy, TradingConfig
from snp500.data import BarStore
from snp500.dataset import HORIZONS, WARMUP_DAYS, load_dataset
from snp500.deep import DeepConfig, DeepModel, to_groups
from snp500.metrics import compute_metrics
from snp500.models import Gbdt, ModelSignal, Ridge, information_coefficient, load_model
from snp500.portfolio import PortfolioConfig
from snp500.sim import SimConfig, simulate_many

TRAIN_START, TRAIN_END, TUNE_YEAR = 2010, 2023, 2024
PURGE_AFTER = 20231220
CAPITAL = 10_000_000
D1 = HORIZONS.index("d1")

VARIANTS = {
    "mlp": DeepConfig(encoder="mlp"),
    "mlp_cross": DeepConfig(encoder="mlp", cross_attention=True),
    "gru": DeepConfig(encoder="gru"),
    "transformer": DeepConfig(encoder="transformer"),
    "transformer_cross": DeepConfig(encoder="transformer", cross_attention=True),
}
SETTINGS = {
    "quantile": (dict(rebalance_every=None, flat_overnight=False, trade_fraction=0.5), dict(mode="quantile", quantile=0.1)),
    "rank": (dict(rebalance_every=None, flat_overnight=False, trade_fraction=0.5), dict(mode="rank")),
}
BLENDS = {
    "blend_ridge_gbdt": ["ridge_daily.json", "gbdt_daily.txt"],
    "blend_gbdt_mlp": ["gbdt_daily.txt", "mlp.pt"],
    "blend_gbdt_gru": ["gbdt_daily.txt", "gru.pt"],
    "blend_ridge_gbdt_gru": ["ridge_daily.json", "gbdt_daily.txt", "gru.pt"],
    "blend_all": ["ridge_daily.json", "gbdt_daily.txt", "mlp.pt", "gru.pt", "transformer.pt"],
}


def purged(data: dict) -> dict:
    keep = data["date"] <= PURGE_AFTER
    return {k: v[keep] for k, v in data.items()}


def fit(args) -> None:
    out = Path(args.models)
    train = purged(load_dataset(args.dataset, list(range(TRAIN_START, TRAIN_END + 1)), sequences=True))
    tune = load_dataset(args.dataset, [TUNE_YEAR], sequences=True)
    tune_ids = tune["date"].astype(np.int64) * 1000 + tune["bar"]
    rows = []

    def report(name, prediction, extra=""):
        ic, t = information_coefficient(prediction, tune["excess"][:, D1], tune_ids)
        rows.append({"model": name, "ic": ic, "t": t})
        print(f"{name:22} IC {ic:+.4f}  t {t:+5.1f}  {extra}", flush=True)

    # Reference points on the same rows: the all-bars models from tune.py, and daily-rows-only fits.
    for file in sorted(out.glob("*_d1_from*")):
        report(file.stem + " (all bars)", load_model(file).predict(tune["x"]))
    ok, ok_tune = np.isfinite(train["z"][:, D1]), np.isfinite(tune["z"][:, D1])
    x, y = train["x"][ok], train["z"][ok, D1].astype(np.float64)
    ridge = Ridge(0.1).fit(x, y)
    ridge.save(out / "ridge_daily.json")
    report("ridge_daily", ridge.predict(tune["x"]))
    gbdt = Gbdt(min_data_in_leaf=500).fit(x, y, tune["x"][ok_tune], tune["z"][ok_tune, D1])
    gbdt.save(out / "gbdt_daily.txt")
    report("gbdt_daily", gbdt.predict(tune["x"]), f"trees {gbdt.booster.best_iteration}")

    train_groups, tune_groups = to_groups(train, True), to_groups(tune, True)
    for name, config in VARIANTS.items():
        model = DeepModel(config).fit(train_groups, tune_groups)
        model.save(out / f"{name}.pt")
        mask = tune_groups["mask"]
        # Padded groups are sorted by id; map predictions back through the same ordering.
        order = np.argsort(tune_ids, kind="stable")
        prediction = np.empty(len(tune_ids))
        prediction[order] = model.predict_groups(tune_groups)[mask]
        report(name, prediction, f"best epoch {model.best_epoch}")
    (out / "deep_fit_results.json").write_text(json.dumps(rows, indent=2))


def trade(args) -> None:
    out = Path(args.models)
    files = {p.stem: p.name for p in sorted(out.glob("*.pt"))}
    files.update({"ridge_daily": "ridge_daily.json", "gbdt_daily": "gbdt_daily.txt"})
    models = {name: load_model(out / file) for name, file in files.items()}
    for name, parts in BLENDS.items():
        if all((out / p).exists() for p in parts):
            models[name] = load_model([out / p for p in parts])
    strategies = {}
    for name, model in models.items():
        for label, (trading, portfolio) in SETTINGS.items():
            config = TradingConfig(capital=CAPITAL, portfolio=PortfolioConfig(**portfolio), **trading)
            strategies[f"{name}/{label}"] = ScoreStrategy(ModelSignal(model), config)
    store = BarStore(args.data_dir)
    start = dt.date(TUNE_YEAR, 1, 1)
    results = simulate_many(
        store.panels(store.days_before(start, WARMUP_DAYS + 5), dt.date(TUNE_YEAR, 12, 31)), strategies, SimConfig(), trade_from=start
    )
    rows = []
    for name, result in results.items():
        m = compute_metrics(result, CAPITAL)
        rows.append({"name": name, "sharpe": m["sharpe_annualized"], "return_pct": 100 * m["return_on_capital"],
                     "turnover": m["turnover_per_day"], "max_drawdown_pct": 100 * m["max_drawdown"] / CAPITAL})
    rows.sort(key=lambda r: -r["sharpe"])
    (out / "deep_trade_results.json").write_text(json.dumps(rows, indent=2))
    print(f"{'strategy':36}{'sharpe':>7}{'net %':>7}{'turn/day':>9}{'maxDD %':>8}")
    for r in rows:
        print(f"{r['name']:36}{r['sharpe']:>7.2f}{r['return_pct']:>7.1f}{r['turnover']:>9.2f}{r['max_drawdown_pct']:>8.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fit")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p = sub.add_parser("trade")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    args = parser.parse_args()
    {"fit": fit, "trade": trade}[args.command](args)
