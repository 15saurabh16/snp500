"""Fit the hand-over LightGBM models on the eight years before 2026 and write them with strategy specs and a manifest.

    uv run python scripts/package_models.py --dataset DIR --dataset-2025 DIR --out models/

Training rows are every decision time of 1 January 2018 to 20 December 2025 (the walk-forward convention: eight years up to
20 December of the year before the one to be traded). No 2026 data is read. Three models, all trained on the 1-day standardised
excess return and traded once a day at 15:30 with the book's original settings:

  lgbm_mse_original   squared error, 31 leaves, 2,000 rows per leaf, 15 trees: the candidate chosen by the pre-set rule
  lgbm_mse_tuned      squared error, 15 leaves, 8,000 rows per leaf, 300 trees: settings tuned on 2024 by AUC
  lgbm_huber_tuned    Huber (threshold 1), 15 leaves, 8,000 rows per leaf, 150 trees: settings tuned on 2024 by AUC

The input to each model is the 61 features in snp500.features.FEATURES, computed live from the bars.
"""

from __future__ import annotations

from snp500.runtime import ensure_single_openmp

ensure_single_openmp()

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import lightgbm as lgb
import numpy as np

from snp500.dataset import HORIZONS
from snp500.features import FEATURES
from snp500.models import Gbdt
from snp500.spec import save_spec

D1 = HORIZONS.index("d1")
TRAIN_FIRST, TRAIN_LAST = 20180101, 20251220
TRADING = dict(rebalance_every=None, flat_overnight=False, trade_fraction=0.5)
PORTFOLIO = dict(mode="quantile", quantile=0.1)
MODELS = {
    "lgbm_mse_original": dict(objective="regression", num_leaves=31, min_data_in_leaf=2000, trees=15,
                              what="Squared error with the original settings. The candidate chosen by the pre-set 2025 selection rule."),
    "lgbm_mse_tuned": dict(objective="regression", num_leaves=15, min_data_in_leaf=8000, trees=300,
                           what="Squared error, settings tuned on 2024 by AUC (15 leaves, 8,000 rows per leaf, 300 trees)."),
    "lgbm_huber_tuned": dict(objective="huber", alpha=1.0, num_leaves=15, min_data_in_leaf=8000, trees=150,
                             what="Huber objective (threshold 1), settings tuned on 2024 by AUC (15 leaves, 8,000 rows per leaf, 150 trees)."),
}


def reference_results(artifacts: Path) -> dict:
    """Out-of-sample numbers saved earlier (walk-forward 2018-2023 and a single run on 2025), for the manifest."""
    out = {}
    try:
        six = json.loads((artifacts / "diag_sharpe_vs_incumbent_to2023.json").read_text())["pooled"]
        c25 = json.loads((artifacts / "diag_check2025_vs_incumbent.json").read_text())["pooled"]
        for name, a, b in (("lgbm_mse_original", "lgb_mse_t15", "check25_incumbent"), ("lgbm_mse_tuned", "lgb_tuned_mse", "check25_tuned_mse"),
                           ("lgbm_huber_tuned", "lgb_tuned_huber1", "check25_tuned_huber1")):
            walk, one = six[a]["trading"], c25[b]["trading"]
            out[name] = {"walk_forward_2018_2023": {"net_return_pct": round(walk["net_return_pct"], 1), "sharpe": round(walk["sharpe"], 2), "max_drawdown_pct": round(walk["max_drawdown_pct"], 1)},
                         "single_run_2025": {"net_return_pct": round(one["net_return_pct"], 1), "sharpe": round(one["sharpe"], 2), "max_drawdown_pct": round(one["max_drawdown_pct"], 1)}}
    except FileNotFoundError:
        pass
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--dataset-2025", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, default=Path(__file__).resolve().parents[1] / "artifacts" / "diagnostics")
    args = parser.parse_args()

    parts = [np.load(args.dataset / f"{y}.npz") for y in range(2018, 2025)] + [np.load(args.dataset_2025 / "2025.npz")]
    x = np.concatenate([p["x"] for p in parts])
    date = np.concatenate([p["date"] for p in parts])
    z = np.concatenate([p["z"][:, D1] for p in parts])
    rows = np.flatnonzero((date >= TRAIN_FIRST) & (date <= TRAIN_LAST) & np.isfinite(z))
    assert date.max() < 20260101, "no 2026 data may be used for training"
    print(f"training rows {len(rows):,}, dates {date[rows].min()} to {date[rows].max()}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    reference = reference_results(args.artifacts)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    manifest = {"features": FEATURES, "training": {"rows": int(len(rows)), "first_date": int(date[rows].min()), "last_date": int(date[rows].max()), "decision_times_per_day": 12,
                                                    "label": "1-day cross-sectionally standardised excess return, clipped at +-4", "source_commit": commit}, "models": {}}
    for name, cfg in MODELS.items():
        extra = {"alpha": cfg["alpha"]} if "alpha" in cfg else {}
        params = Gbdt(objective=cfg["objective"], num_leaves=cfg["num_leaves"], min_data_in_leaf=cfg["min_data_in_leaf"], **extra).params
        booster = lgb.train(params, lgb.Dataset(x[rows], z[rows], feature_name=FEATURES, free_raw_data=False), num_boost_round=cfg["trees"])
        path = args.out / f"{name}.txt"
        booster.save_model(str(path))
        notes = {"description": cfg["what"], "training_window": f"{date[rows].min()} to {date[rows].max()}", "reference_results": reference.get(name, {})}
        save_spec(args.out / f"{name}.json", f"{name}.txt", TRADING, PORTFOLIO, notes)
        manifest["models"][name] = {"description": cfg["what"], "objective": cfg["objective"], "num_leaves": cfg["num_leaves"], "min_data_in_leaf": cfg["min_data_in_leaf"], "trees": cfg["trees"],
                                    **extra, "model_file": f"{name}.txt", "spec_file": f"{name}.json", "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "reference_results": reference.get(name, {})}
        print(f"{name}: {cfg['trees']} trees, {path.stat().st_size / 1e3:.0f} KB", flush=True)
    (args.out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
