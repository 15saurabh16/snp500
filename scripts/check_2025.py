"""One labelled run on 2025 of three pre-named LightGBM models; nothing is chosen from it.

    uv run python scripts/check_2025.py --dataset DIR --dataset-2025 DIR --models DIR --out DIR

The models are fixed before the run: the incumbent (squared error, 31 leaves, 2,000 rows per leaf, 15 trees), the
squared-error model tuned on 2024 (15 / 8000 / 300) and the tuned Huber 1 model (15 / 8000 / 150). Each is fitted on 1 January
2017 to 20 December 2024 (the walk-forward window) and scores the 15:30 rows of 2025. Forecasts are saved as
check25_<name>_2025.npz for diagnostics.py --first-year 2025 --last-year 2025.
"""

from __future__ import annotations

from snp500.runtime import ensure_single_openmp

ensure_single_openmp()

import argparse
import json
from pathlib import Path

import numpy as np

from snp500.dataset import HORIZONS
from tune_tail import fit_objective

D1 = HORIZONS.index("d1")

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--dataset-2025", type=Path, required=True)
parser.add_argument("--models", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

tuned_mse = json.loads((args.models / "tune_tail.json").read_text())["best"]["mse"].split("|")[1:]
tuned_huber = json.loads((args.models / "tune_huber.json").read_text())["best"]["huber1"].split("|")[1:]
CONFIGS = {
    "incumbent": ("mse", 31, 2000, 15),
    "tuned_mse": ("mse", *map(int, tuned_mse)),
    "tuned_huber1": ("huber1", *map(int, tuned_huber)),
}
print("configurations (objective, leaves, rows per leaf, trees):", CONFIGS, flush=True)

parts = [np.load(args.dataset / f"{y}.npz") for y in range(2017, 2025)] + [np.load(args.dataset_2025 / "2025.npz")]
x = np.concatenate([p["x"] for p in parts])
date, symbol, daily, bar = (np.concatenate([p[k] for p in parts]) for k in ("date", "symbol", "daily", "bar"))
z = np.concatenate([p["z"][:, D1] for p in parts])
excess = np.concatenate([p["excess"][:, D1] for p in parts])
key = date.astype(np.int64) * 1000 + bar
rows = np.flatnonzero((date <= 20241220) & np.isfinite(z))
test = np.flatnonzero((date >= 20250101) & daily)
assert date[rows].min() >= 20170101 and date[test].max() <= 20251231
print(f"train rows {len(rows):,} ({date[rows].min()} to {date[rows].max()}), test rows {len(test):,}", flush=True)
args.out.mkdir(parents=True, exist_ok=True)
for name, (objective, leaves, min_data, trees) in CONFIGS.items():
    score = fit_objective(objective, x, z, key, rows, leaves, min_data, trees)(x[test], trees)
    np.savez(args.out / f"check25_{name}_2025.npz", date=date[test], symbol=symbol[test], score=score.astype(np.float32)[:, None], excess=excess[test], z=z[test])
    print(f"{name} done", flush=True)
