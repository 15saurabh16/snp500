"""A strategy spec is a small JSON file: which model to load and how to trade its scores."""

from __future__ import annotations

import json
from pathlib import Path

from snp500.baselines import ScoreStrategy, TradingConfig
from snp500.extras import ExtendedModelSignal
from snp500.models import ModelSignal, load_model
from snp500.portfolio import PortfolioConfig


def save_spec(path: Path, model_file: str | list[str], trading: dict, portfolio: dict, notes: dict | None = None, features: str = "rank") -> None:
    """`features` is "rank" (the 61 standard inputs) or "rank+z+h" (the standard ranks plus the magnitude and own-history blocks, see extras.py)."""
    spec = {"model": model_file, "features": features, "trading": trading, "portfolio": portfolio, "notes": notes or {}}
    Path(path).write_text(json.dumps(spec, indent=2))


def load_strategy(path: Path, capital: float) -> ScoreStrategy:
    path = Path(path)
    spec = json.loads(path.read_text())
    files = spec["model"]
    model = load_model([path.parent / f for f in files] if isinstance(files, list) else path.parent / files)
    trading = TradingConfig(capital=capital, portfolio=PortfolioConfig(**spec["portfolio"]), **spec["trading"])
    features = spec.get("features", "rank")
    signal = ModelSignal(model, trading.universe_size) if features == "rank" else ExtendedModelSignal(model, features, trading.universe_size)
    return ScoreStrategy(signal, trading)
