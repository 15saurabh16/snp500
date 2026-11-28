"""Check the packaged models in models/ without any market data.

    uv run python scripts/verify_package.py

Confirms that each model file matches its SHA-256 in MANIFEST.json, has the recorded number of trees and the 61 features the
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

from snp500.features import FEATURES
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
    print("all checks passed" if not failures else f"{len(failures)} check(s) failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
