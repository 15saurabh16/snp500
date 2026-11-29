"""Package the trained neural networks for hand-over: weights, strategy specs and a manifest in models/neural/.

    uv run python scripts/package_neural.py --source DIR_WITH_PT_FILES --out models/neural

The weights are the networks trained earlier in this project, not refitted for 2026. Unlike the LightGBM models in models/,
which were fitted on 2018 to 20 December 2025, these were trained on 2010 to 2023 with the stopping epoch of each seed chosen on
2024 (three seeds per network, averaged), so they have seen nothing after 2023. All forecast the 1-day (and 5-day) standardised
excess return from the same 61 features and are traded with the same book as the LightGBM models. To refit them on newer data, see
scripts/deep.py and scripts/deep_all_times.py.
"""

from __future__ import annotations

from snp500.runtime import ensure_single_openmp

ensure_single_openmp()

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch

from snp500.features import FEATURES
from snp500.spec import save_spec

TRADING = dict(rebalance_every=None, flat_overnight=False, trade_fraction=0.5)
PORTFOLIO = dict(mode="quantile", quantile=0.1)
ONLY_1530 = "Trained on the 15:30 rows of 2010-2023."
ALL_TIMES = "Trained on all 12 decision times of 2010-2023."
NETWORKS = {
    "mlp": ("Two-layer MLP on the 61 features.", ONLY_1530),
    "mlp_cross": ("MLP with one layer of attention across the stocks trading at the same moment.", ONLY_1530),
    "gru": ("GRU over each stock's 60-day history, joined to the 61 features.", ONLY_1530),
    "transformer": ("Transformer over each stock's 60-day history, joined to the 61 features.", ONLY_1530),
    "transformer_cross": ("Transformer on the history plus attention across stocks.", ONLY_1530),
    "transformer_all": ("Transformer over the 60-day history, joined to the 61 features.", ALL_TIMES),
    "transformer_cross_all": ("Transformer on the history plus attention across stocks.", ALL_TIMES),
}
# Mean of the yearly Sharpe ratios over 2018-2023 in the refit-every-year walk-forward of the same recipe (not of these exact weights).
RECIPE_REFERENCE = {"mlp": 0.68, "gru": 0.64, "transformer_all": 0.67, "blend_lightgbm_mlp": 0.86}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="folder with the .pt files (and gbdt_daily.txt); also searched in <source>/v2")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    def find(name: str) -> Path:
        for folder in (args.source / "v2", args.source):
            if (folder / name).exists():
                return folder / name
        raise FileNotFoundError(name)

    manifest = {"features": FEATURES, "models": {}, "note": "Trained on data up to 2023 only (stopping epoch chosen on 2024); not refitted on 2024 or 2025."}
    for name, (what, trained) in NETWORKS.items():
        source = find(f"{name}.pt")
        payload = torch.load(source, map_location="cpu", weights_only=False)
        assert payload["features"] == FEATURES, f"{name}: trained on a different feature list"
        shutil.copyfile(source, args.out / f"{name}.pt")
        config = payload["config"]
        notes = {"description": f"{what} {trained}", "trained_through": 2023, "stopping_epoch_chosen_on": 2024, "seeds": len(payload["states"])}
        save_spec(args.out / f"{name}.json", f"{name}.pt", TRADING, PORTFOLIO, notes)
        manifest["models"][name] = {"description": f"{what} {trained}", "encoder": config["encoder"], "cross_attention": config["cross_attention"], "hidden": config["hidden"],
                                    "seeds": len(payload["states"]), "best_epoch": payload["best_epoch"], "model_file": f"{name}.pt", "spec_file": f"{name}.json",
                                    "sha256": hashlib.sha256((args.out / f"{name}.pt").read_bytes()).hexdigest(), "recipe_reference_2018_2023_mean_yearly_sharpe": RECIPE_REFERENCE.get(name)}
        print(f"{name}: {(args.out / f'{name}.pt').stat().st_size / 1e6:.2f} MB, {len(payload['states'])} seeds, epoch {payload['best_epoch']}", flush=True)

    shutil.copyfile(find("gbdt_daily.txt"), args.out / "gbdt_daily.txt")
    blend = "blend_lightgbm_mlp"
    save_spec(args.out / f"{blend}.json", ["gbdt_daily.txt", "mlp.pt"], TRADING, PORTFOLIO,
              {"description": "Average of a LightGBM (trained on 2010-2023) and the MLP, each put on a common scale. A finalist in the pre-set 2025 comparison.", "trained_through": 2023})
    manifest["models"][blend] = {"description": "Average of a LightGBM (2010-2023) and the MLP, each put on a common scale. A finalist in the pre-set 2025 comparison.",
                                 "model_files": ["gbdt_daily.txt", "mlp.pt"], "spec_file": f"{blend}.json", "sha256_gbdt_daily": hashlib.sha256((args.out / "gbdt_daily.txt").read_bytes()).hexdigest(),
                                 "recipe_reference_2018_2023_mean_yearly_sharpe": RECIPE_REFERENCE[blend]}
    (args.out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print("wrote", args.out / "MANIFEST.json")


if __name__ == "__main__":
    main()
