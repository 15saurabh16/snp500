"""Check the packaged models in models/, models/neural/ and models/neural_refit/ without any market data.

    uv run python scripts/verify_package.py

Confirms that each model file matches its SHA-256 in MANIFEST.json (the LightGBM models, and the neural networks if models/neural/ is present), has the recorded number of trees and the 61 features the
code expects, produces finite and varied scores, and that each strategy spec loads into the book described in the README. Also
confirms the training window ends before 2026. Exits non-zero on any failure.
"""

from __future__ import annotations

from snp500.runtime import ensure_single_openmp

ensure_single_openmp()

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from snp500.features import FEATURES, SEQUENCE_CHANNELS, SEQUENCE_DAYS
from snp500.models import load_model
from snp500.spec import load_strategy

MODELS = Path(__file__).resolve().parents[1] / "models"


def main() -> int:
    manifest = json.loads((MODELS / "MANIFEST.json").read_text())
    failures = []

    def check(ok: bool, message: str) -> None:
        print(("ok    " if ok else "FAIL  ") + message)
        if not ok:
            failures.append(message)

    check(manifest["features"] == FEATURES, f"manifest feature list matches the code ({len(FEATURES)} features)")
    check(manifest["training"]["last_date"] < 20260101, f"training window ends {manifest['training']['last_date']}, before 2026")
    x = np.random.default_rng(0).uniform(-0.5, 0.5, size=(50, len(FEATURES))).astype(np.float32)
    for name, entry in manifest["models"].items():
        path = MODELS / entry["model_file"]
        check(hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], f"{name}: file matches its SHA-256")
        model = load_model(path)
        check(model.booster.num_trees() == entry["trees"], f"{name}: {entry['trees']} trees")
        scores = model.predict(x)
        check(bool(np.isfinite(scores).all() and scores.std() > 0), f"{name}: finite, varied scores on random inputs")
        config = load_strategy(MODELS / entry["spec_file"], 10_000_000).config
        book = config.rebalance_every is None and not config.flat_overnight and config.trade_fraction == 0.5
        book = book and config.portfolio.mode == "quantile" and config.portfolio.quantile == 0.1 and config.portfolio.inverse_vol
        check(book, f"{name}: spec loads into the documented book (daily, half the gap, top and bottom 10%, inverse volatility)")

    neural = MODELS / "neural"
    if (neural / "MANIFEST.json").exists():
        manifest = json.loads((neural / "MANIFEST.json").read_text())
        check(manifest["features"] == FEATURES, "neural manifest feature list matches the code")
        history = np.random.default_rng(1).normal(size=(50, SEQUENCE_DAYS, len(SEQUENCE_CHANNELS))).astype(np.float32)
        for name, entry in manifest["models"].items():
            if "model_file" in entry:
                check(hashlib.sha256((neural / entry["model_file"]).read_bytes()).hexdigest() == entry["sha256"], f"{name}: file matches its SHA-256")
            else:
                check(hashlib.sha256((neural / "gbdt_daily.txt").read_bytes()).hexdigest() == entry["sha256_gbdt_daily"], f"{name}: LightGBM part matches its SHA-256")
            strategy = load_strategy(neural / entry["spec_file"], 10_000_000)
            model = strategy.signal.model
            scores = model.predict(x, history) if getattr(model, "uses_sequence", False) else model.predict(x)
            check(bool(np.isfinite(scores).all() and scores.std() > 0), f"{name}: spec loads; finite, varied scores on random inputs")
            config = strategy.config
            book = config.rebalance_every is None and not config.flat_overnight and config.trade_fraction == 0.5 and config.portfolio.mode == "quantile" and config.portfolio.quantile == 0.1
            check(book, f"{name}: documented book")
    refit = MODELS / "neural_refit"
    if (refit / "MANIFEST.json").exists():
        manifest = json.loads((refit / "MANIFEST.json").read_text())
        check(manifest["features"] == FEATURES, "neural_refit manifest feature list matches the code")
        for name, entry in manifest["models"].items():
            check(hashlib.sha256((refit / entry["model_file"]).read_bytes()).hexdigest() == entry["sha256"], f"{name}: file matches its SHA-256")
            strategy = load_strategy(refit / entry["spec_file"], 10_000_000)
            model = strategy.signal.model
            check(type(strategy.signal).__name__ == "ExtendedModelSignal" and strategy.signal.features_name == entry["feature_set"], f"{name}: spec builds the {entry['feature_set']} features live")
            wide = np.random.default_rng(2).uniform(-0.5, 0.5, size=(50, model.config.inputs)).astype(np.float32)
            scores = model.predict(wide)
            check(model.config.inputs == entry["inputs"] and bool(np.isfinite(scores).all() and scores.std() > 0), f"{name}: {entry['inputs']} inputs, finite, varied scores")
            config = strategy.config
            check(config.rebalance_every is None and config.trade_fraction == 0.5 and config.portfolio.quantile == 0.1, f"{name}: documented book")
    print("all checks passed" if not failures else f"{len(failures)} check(s) failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
