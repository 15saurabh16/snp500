"""Does older data help? Two tests on the 1-day forecast, for ridge and LightGBM.

Test 1 (frozen-model decay): fit on 2010-2018 (early stopping on 2019), then score each year
2020-2024 without refitting, against models refitted every year on the eight years before it.

Test 2 (windows and recency weighting): fit on windows starting in 2010, 2016 and 2020, and on all
data from 2010 with recent years weighted more (half-lives of 2 and 4 years), and score 2022-2024.

Every fit uses the last year before the test year only to stop training early (LightGBM) and drops
rows after 20 December of each training year so 1-day labels do not reach into the next year.
The test year is never used for fitting or stopping.

    uv run python scripts/window_tests.py --dataset DIR --out FILE
"""

from __future__ import annotations

from snp500.runtime import ensure_single_openmp

ensure_single_openmp()

import argparse
import json
import time
from pathlib import Path

import numpy as np

from snp500.dataset import HORIZONS
from snp500.models import Gbdt, Ridge, information_coefficient

YEARS = range(2010, 2025)
D1 = HORIZONS.index("d1")
RIDGE_ALPHA = 0.1


class Data:
    def __init__(self, directory: Path):
        parts = [np.load(Path(directory) / f"{y}.npz") for y in YEARS]
        self.x = np.concatenate([p["x"] for p in parts])
        self.date = np.concatenate([p["date"] for p in parts])
        self.bar = np.concatenate([p["bar"] for p in parts])
        self.daily = np.concatenate([p["daily"] for p in parts])
        self.z = np.concatenate([p["z"][:, D1] for p in parts])
        self.excess = np.concatenate([p["excess"][:, D1] for p in parts])
        self.group = self.date.astype(np.int64) * 1000 + self.bar
        self.year_fraction = self.date // 10000 + ((self.date // 100) % 100 - 1) / 12 + (self.date % 100 - 1) / 365

    def span(self, first_year: int, last_year: int, last_day: int = 1220) -> slice:
        lo = np.searchsorted(self.date, first_year * 10000 + 101, side="left")
        hi = np.searchsorted(self.date, last_year * 10000 + last_day, side="right")
        return slice(lo, hi)


def score(model, data: Data, year: int) -> dict[str, float]:
    rows = data.span(year, year, last_day=1231)
    prediction = model.predict(data.x[rows])
    out = {}
    for name, mask in (("1530", data.daily[rows]), ("all", np.ones(rows.stop - rows.start, dtype=bool))):
        ic, t = information_coefficient(prediction[mask], data.excess[rows][mask], data.group[rows][mask])
        out[f"ic_{name}"], out[f"t_{name}"] = ic, t
    return out


def fit_both(data: Data, first: int, last: int, valid_year: int, test_year: int, half_life: float | None = None):
    """Fit ridge and LightGBM on [first, last], stop LightGBM early on `valid_year`."""
    rows = data.span(first, last)
    keep = np.flatnonzero(np.isfinite(data.z[rows])) + rows.start
    x, y = data.x[keep], data.z[keep]
    weights = None if half_life is None else 0.5 ** ((test_year - data.year_fraction[keep]) / half_life)
    valid = data.span(valid_year, valid_year)
    ok = np.isfinite(data.z[valid])
    started = time.time()
    gbdt = Gbdt().fit(x, y, data.x[valid][ok], data.z[valid][ok], weight=weights)
    ridge = Ridge(RIDGE_ALPHA).fit(x, y.astype(np.float64), weights=weights)
    trees = gbdt.booster.best_iteration or gbdt.booster.num_trees()
    print(f"    fitted on {len(keep):,} rows in {time.time() - started:.0f}s, LightGBM trees {trees}", flush=True)
    return {"lightgbm": gbdt, "ridge": ridge}, len(keep), trees


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = Data(args.dataset)
    results: dict = {"frozen": {}, "rolling": {}, "windows": {}}

    def save():
        args.out.write_text(json.dumps(results, indent=2))

    print("Test 1: frozen models fitted on 2010-2018 against models refitted each year", flush=True)
    models, rows, trees = fit_both(data, 2010, 2018, 2019, test_year=2019)
    results["frozen"]["fit"] = {"rows": rows, "trees": trees}
    for year in range(2020, 2025):
        for name, model in models.items():
            results["frozen"].setdefault(name, {})[str(year)] = score(model, data, year)
    save()
    for year in range(2020, 2025):
        print(f"  rolling, test year {year}", flush=True)
        models, rows, trees = fit_both(data, year - 9, year - 2, year - 1, test_year=year)
        for name, model in models.items():
            results["rolling"].setdefault(name, {})[str(year)] = score(model, data, year)
            print(f"    {name}: IC at 15:30 frozen {results['frozen'][name][str(year)]['ic_1530']:+.4f}, refitted {results['rolling'][name][str(year)]['ic_1530']:+.4f}", flush=True)
        save()

    print("Test 2: training windows and recency weighting", flush=True)
    variants = {
        "from 2010": dict(first=2010),
        "from 2016": dict(first=2016),
        "from 2020": dict(first=2020),
        "from 2010, half-life 4 years": dict(first=2010, half_life=4.0),
        "from 2010, half-life 2 years": dict(first=2010, half_life=2.0),
    }
    for year in (2022, 2023, 2024):
        for label, spec in variants.items():
            if spec["first"] > year - 3:
                continue  # fewer than two training years once a validation year is held out
            print(f"  test year {year}: {label}", flush=True)
            models, rows, trees = fit_both(data, spec["first"], year - 2, year - 1, test_year=year, half_life=spec.get("half_life"))
            for name, model in models.items():
                result = score(model, data, year)
                result.update({"rows": rows, "trees": trees})
                results["windows"].setdefault(label, {}).setdefault(name, {})[str(year)] = result
                print(f"    {name}: IC at 15:30 {result['ic_1530']:+.4f} (t {result['t_1530']:+.1f}), all times {result['ic_all']:+.4f}", flush=True)
            save()
    print("done", flush=True)


if __name__ == "__main__":
    main()
