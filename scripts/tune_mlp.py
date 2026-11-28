"""Retune the MLP's size and optimiser settings on 2024 for each loss, then check on 2018-2023.

    uv run python scripts/tune_mlp.py tune  --dataset DIR --models DIR [--losses mse pairwise pairwise_gap_ivol]
    uv run python scripts/tune_mlp.py check --dataset DIR --models DIR --out DIR

The same 24-setting grid (hidden width, dropout, learning rate, weight decay) goes through every loss. Each setting trains
on 2016 to 20 December 2022, keeps each seed's best epoch on 2023, and is scored on the 2024 rows at 15:30 by the AUC of
the seed-averaged forecast (top 10% against bottom 10%). The choice for each loss is its best 2024 AUC. `check` then runs
the loss_tests.py walk-forward on 2018-2023 with the chosen settings, saving forecasts as mlp_tuned_<loss>_<year>.npz.
"""

from __future__ import annotations

from snp500.runtime import ensure_single_openmp

ensure_single_openmp()

import argparse
import itertools
import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from diagnostics import day_metrics
from snp500.dataset import HORIZONS, load_dataset
from snp500.deep import DeepModel, to_groups

D1 = HORIZONS.index("d1")
GRID = list(itertools.product((64, 128, 256), (0.1, 0.3), (3e-4, 1e-3), (1e-4, 1e-2)))


def tune(args) -> None:
    base = DeepModel.load(args.models / "mlp.pt").config
    daily_vol = np.load(args.vol)

    def groups_of(data, keep=None):
        data = {k: (v if keep is None else v[keep]) for k, v in data.items() if k != "sequence"}
        data["vol"] = daily_vol["vol"][np.searchsorted(daily_vol["date"], data["date"]), data["symbol"]]
        return to_groups(data, False)

    train = load_dataset(args.dataset, list(range(2016, 2023)), sequences=True)
    train_groups = groups_of(train, train["date"] <= 20221220)
    valid_groups = groups_of(load_dataset(args.dataset, [2023], sequences=True))
    test = load_dataset(args.dataset, [2024], sequences=True)
    test_groups = groups_of(test)
    results, started = {}, time.time()
    for hidden, dropout, lr, weight_decay in GRID:
        for loss in args.losses:
            config = replace(base, loss=loss, epochs=10, seeds=3, hidden=hidden, dropout=dropout, lr=lr, weight_decay=weight_decay)
            model = DeepModel(config).fit(train_groups, valid_groups)
            score = model.predict_groups(test_groups)[test_groups["mask"]]
            m = day_metrics(test["date"], test["symbol"], score, test["excess"][:, D1])
            results[f"{loss}|{hidden}|{dropout}|{lr}|{weight_decay}"] = {"auc": float(np.nanmean(m["auc"])), "ic": float(np.nanmean(m["ic"])), "epochs": model.best_epochs}
        print(f"hidden {hidden} dropout {dropout} lr {lr} wd {weight_decay} done ({(time.time() - started) / 60:.1f} min)", flush=True)
        (args.models / "tune_mlp.json").write_text(json.dumps({"grid": results}, indent=2))
    best = {l: max((k for k in results if k.startswith(l + "|")), key=lambda k: results[k]["auc"]) for l in args.losses}
    (args.models / "tune_mlp.json").write_text(json.dumps({"grid": results, "best": best}, indent=2))
    for l in args.losses:
        ranked = sorted((k for k in results if k.startswith(l + "|")), key=lambda k: -results[k]["auc"])
        print(f"\n{l}: top 5 by 2024 AUC (of {len(ranked)}); median AUC {np.median([results[k]['auc'] for k in ranked]):.4f}")
        for k in ranked[:5]:
            print(f"  {k:34} AUC {results[k]['auc']:.4f}  IC {results[k]['ic']:.4f}")
    print("done", flush=True)


def check(args) -> None:
    best = json.loads((args.models / "tune_mlp.json").read_text())["best"]
    for loss, key in best.items():
        _, hidden, dropout, lr, weight_decay = key.split("|")
        print(f"{loss}: hidden {hidden} dropout {dropout} lr {lr} weight decay {weight_decay}", flush=True)
        subprocess.run([sys.executable, str(Path(__file__).with_name("loss_tests.py")), "neural", "--dataset", str(args.dataset), "--models", str(args.models), "--out", str(args.out),
                        "--loss", loss, "--years", *map(str, range(2018, 2024)), "--hidden", hidden, "--dropout", dropout, "--lr", lr, "--weight-decay", weight_decay, "--tag", "tuned_"], check=True)
    print("done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("tune", "check"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--models", type=Path, required=True)
        if name == "tune":
            p.add_argument("--losses", nargs="*", default=["mse", "pairwise", "pairwise_gap_ivol"])
            p.add_argument("--vol", type=Path, default=Path("/tmp/snp500_data/vol_20d.npz"))
        else:
            p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"tune": tune, "check": check}[args.command](args)
