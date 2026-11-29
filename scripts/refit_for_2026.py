"""Refit the two selected MLPs (rank + z + h features) for trading 2026, and package them in models/neural_refit/.

    uv run python scripts/refit_for_2026.py --dataset DIR --extras DIR --out models/neural_refit

Same protocol as the 2018-2023 walk-forward that produced the evidence for these two models, shifted to the 2026 test year:
train on the seven years 2018-2024 (rows up to 20 December 2024), use 2025 only to choose each seed's stopping epoch, 5 seeds
averaged. `mlp_zh` trains on the 15:30 rows only; `mlp_alltimes_zh` on every decision time (6 epochs). The dataset and extras folders must
contain the years 2018-2025. No 2026 data is read. The specs set `"features": "rank+z+h"`, which makes `snp500 evaluate` build the extra
feature blocks live (see src/snp500/extras.py and scripts/check_live_features.py).
"""

from __future__ import annotations

from snp500.runtime import ensure_single_openmp

ensure_single_openmp()

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from mlp_variants import groups_of, load_years
from snp500.deep import DeepConfig, DeepModel
from snp500.features import FEATURES
from snp500.spec import save_spec

TRADING = dict(rebalance_every=None, flat_overnight=False, trade_fraction=0.5)
PORTFOLIO = dict(mode="quantile", quantile=0.1)
FEATURE_SET = "rank+z+h"
MODELS = {
    "mlp_zh": (False, 10, "MLP on the standard ranks plus the magnitude (z) and own-history (h) blocks, trained on the 15:30 rows."),
    "mlp_alltimes_zh": (True, 6, "The same MLP trained on every decision time of the day (6 epochs); scored at 15:30."),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--extras", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, default=Path(__file__).resolve().parents[1] / "artifacts" / "diagnostics")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = load_years(args.dataset, args.extras, range(2018, 2026), FEATURE_SET)
    assert data["date"].max() < 20260101, "no 2026 data may be used"
    year = data["date"] // 10000
    valid_mask = (year == 2025) & data["daily"]
    reference = {}
    try:
        combos = json.loads((args.artifacts / "diag_mlp_combos_to2023.json").read_text())
        for name, key in (("mlp_zh", "mlp_f_zh"), ("mlp_alltimes_zh", "mlp_c_alltimes_zh")):
            p, t = combos["pooled"][key], combos["pooled"][key]["trading"]
            reference[name] = {"auc": round(p["auc"], 4), "weighted_spread_bp_per_day": round(p["wspread_bp"], 1), "net_return_pct": round(t["net_return_pct"], 1), "sharpe": round(t["sharpe"], 2)}
    except FileNotFoundError:
        pass
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    manifest = {"features": FEATURES, "feature_set": FEATURE_SET, "models": {}, "note": "Trained on 2018-2024 (rows up to 2024-12-20); 2025 only chose each seed's stopping epoch. Not refitted on 2025."}
    for name, (all_times, epochs, what) in MODELS.items():
        train_mask = (year >= 2018) & (year <= 2024) & (data["date"] <= 20241220) & (all_times | data["daily"])
        train_groups, _ = groups_of(data, train_mask, FEATURE_SET, None)
        valid_groups, _ = groups_of(data, valid_mask, FEATURE_SET, None)
        width = train_groups["x"].shape[-1]
        config = DeepConfig(encoder="mlp", hidden=128, dropout=0.2, lr=1e-3, weight_decay=1e-4, loss="mse", epochs=epochs, seeds=5, inputs=width)
        model = DeepModel(config).fit(train_groups, valid_groups)
        path = args.out / f"{name}.pt"
        model.save(path)
        save_spec(args.out / f"{name}.json", f"{name}.pt", TRADING, PORTFOLIO, {"description": what, "trained_through": 2024, "stopping_epoch_chosen_on": 2025}, features=FEATURE_SET)
        manifest["models"][name] = {"description": what, "feature_set": FEATURE_SET, "inputs": width, "seeds": len(model.nets), "best_epochs": [int(e) for e in model.best_epochs], "epochs": epochs,
                                    "training_rows": int(train_mask.sum()), "validation_rows": int(valid_mask.sum()), "model_file": f"{name}.pt", "spec_file": f"{name}.json",
                                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "source_commit": commit, "recipe_reference_2018_2023": reference.get(name, {})}
        print(f"{name}: {width} inputs, {int(train_mask.sum()):,} training rows, best epochs per seed {model.best_epochs}, {path.stat().st_size / 1e6:.2f} MB", flush=True)
        del train_groups, valid_groups, model
    (args.out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
