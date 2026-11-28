"""Plan 2, phases 3 and 4 on the MLP: feature sets, all 12 decision times, and the residual MLP.

    uv run python scripts/mlp_variants.py walk --name NAME [--features rank|rank+z|rank+h|rank+z+h|rank+z+h+m] [--all-times]
        [--encoder mlp|resmlp --hidden H --blocks B --dropout D --lr L --weight-decay W] [--loss mse] [--years 2018 ... 2023]
    uv run python scripts/mlp_variants.py tune24 --name NAME ... (same options; one fit for 2024, printed and saved)

Same protocol as loss_tests.py neural: a test year's model trains on the eight years before it except the last (rows up to
20 December two years back), each of 5 seeds keeps its best epoch by rank correlation on that last year's 15:30 rows, and the
test is that year's 15:30 rows. `--all-times` trains on every decision time of the day instead of 15:30 only (validation and
test stay at 15:30). `tune24` trains on 2016 to 2022, validates on 2023 and scores 2024, with 3 seeds, for choosing settings.

Feature sets: rank = the 61 standard inputs; z = robust cross-sectional magnitude of each ranked feature; h = each stock's
value relative to its own previous 60 sessions; m = missing-value flags for the features that have any in the training rows.
"""

from __future__ import annotations

from snp500.runtime import ensure_single_openmp

ensure_single_openmp()

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from diagnostics import day_metrics
from snp500.dataset import HORIZONS
from snp500.deep import DeepConfig, DeepModel, to_groups

D1 = HORIZONS.index("d1")
KEYS = ("x", "date", "bar", "symbol", "excess", "z", "daily")


def tokens(features: str) -> set[str]:
    parts = set(features.split("+")[1:])
    assert features.split("+")[0] == "rank" and parts <= {"z", "h", "m", "p", "c", "l"}, f"unknown feature set {features}"
    return parts


def load_years(dataset: Path, extras: Path, years, features: str, sequences: bool = False, peers: Path | None = None, lead: Path | None = None) -> dict[str, np.ndarray]:
    parts_wanted = tokens(features)
    need_extras = bool(parts_wanted & {"z", "h", "m"})
    parts = []
    for year in years:
        p = np.load(dataset / f"{year}.npz")
        part = {k: p[k] for k in KEYS}
        if need_extras:
            e = np.load(extras / f"{year}.npz")
            for k in ("date", "bar", "symbol"):
                assert np.array_equal(e[k], part[k]), f"{year}: extras rows differ from the dataset in {k}"
            part.update(xz=e["xz"], xh=e["xh"], miss=e["miss"])
        if parts_wanted & {"p", "c"}:
            q = np.load(peers / f"{year}.npz")
            for k in ("date", "bar", "symbol"):
                assert np.array_equal(q[k], part[k]), f"{year}: peer rows differ from the dataset in {k}"
            part.update(peer=q["peer"], cluster=q["cluster"])
        if "l" in parts_wanted:
            q = np.load(lead / f"{year}.npz")
            for k in ("date", "bar", "symbol"):
                assert np.array_equal(q[k], part[k]), f"{year}: lead-lag rows differ from the dataset in {k}"
            part.update(lead=q["lead"])
        if sequences:
            history = np.load(dataset / f"{year}_sequences.npy")
            keep = part["daily"]
            assert len(history) == keep.sum(), f"{year}: histories are not stored for the daily rows only"
            part = {k: v[keep] for k, v in part.items()}
            part["sequence"] = history
        parts.append(part)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def design(data: dict, features: str, miss_columns: np.ndarray | None) -> np.ndarray:
    want = tokens(features)
    blocks = [data["x"]]
    if "z" in want:
        blocks.append(data["xz"].astype(np.float32))
    if "h" in want:
        blocks.append(data["xh"].astype(np.float32))
    if "m" in want:
        blocks.append(data["miss"][:, miss_columns].astype(np.float32))
    if "p" in want:
        blocks.append(data["peer"].astype(np.float32))
    if "c" in want:
        blocks.append(data["cluster"].astype(np.float32))
    if "l" in want:
        blocks.append(data["lead"].astype(np.float32))
    return np.concatenate(blocks, axis=1)


def missing_columns(data: dict, mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(data["miss"][mask].any(axis=0))


def groups_of(data: dict, mask: np.ndarray, features: str, miss_columns):
    sub = {k: v[mask] for k, v in data.items() if k not in ("xz", "xh", "miss", "daily", "peer", "cluster", "lead")}
    sub["x"] = design({**{k: v[mask] for k, v in data.items()}}, features, miss_columns)
    return to_groups(sub, "sequence" in sub), sub


def fit_and_score(args, config: DeepConfig, data: dict, test_year: int, train_years: list[int], valid_year: int, train_last_date: int):
    need = args.features != "rank"
    miss = None
    train_mask = np.isin(data["date"] // 10000, train_years) & (data["date"] <= train_last_date)
    if not args.all_times:
        train_mask &= data["daily"]
    if "m" in tokens(args.features):
        miss = missing_columns(data, train_mask)
    valid_mask = (data["date"] // 10000 == valid_year) & data["daily"]
    test_mask = (data["date"] // 10000 == test_year) & data["daily"]
    train_groups, _ = groups_of(data, train_mask, args.features, miss)
    valid_groups, _ = groups_of(data, valid_mask, args.features, miss)
    width = train_groups["x"].shape[-1]
    config = replace(config, inputs=width)
    model = DeepModel(config).fit(train_groups, valid_groups)
    del train_groups, valid_groups
    test_groups, test = groups_of(data, test_mask, args.features, miss)
    scores = np.stack([model._predict_groups(net, test_groups)[test_groups["mask"]] for net in model.nets], axis=1)
    return model, scores, test, width


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["walk", "tune24"])
    parser.add_argument("--dataset", type=Path, default=Path("/tmp/snp500_data/dataset"))
    parser.add_argument("--extras", type=Path, default=Path("/tmp/snp500_data/dataset_extras"))
    parser.add_argument("--out", type=Path, default=Path("/tmp/snp500_data/forecasts"))
    parser.add_argument("--models", type=Path, default=Path("/tmp/snp500_data/models"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--features", default="rank", help="rank, plus any of +z +h +m +p +c, e.g. rank+z+h or rank+p+c")
    parser.add_argument("--peers", type=Path, default=Path("/tmp/snp500_data/dataset_peers"))
    parser.add_argument("--lead", type=Path, default=Path("/tmp/snp500_data/dataset_lead"))
    parser.add_argument("--all-times", action="store_true")
    parser.add_argument("--encoder", default="mlp", choices=["mlp", "resmlp", "tcn"])
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--loss", default="mse")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seeds", type=int)
    parser.add_argument("--years", type=int, nargs="*", default=list(range(2018, 2024)))
    args = parser.parse_args()

    epochs = args.epochs or (6 if args.all_times else 10)
    seeds = args.seeds or (3 if args.command == "tune24" else 5)
    config = DeepConfig(encoder=args.encoder, hidden=args.hidden, blocks=args.blocks, dropout=args.dropout, lr=args.lr, weight_decay=args.weight_decay,
                        loss=args.loss, epochs=epochs, seeds=seeds)
    tokens(args.features)
    sequences = args.encoder == "tcn"
    assert not (sequences and args.all_times), "histories are stored for the 15:30 rows only"
    print(f"{args.name}: features {args.features}, all times {args.all_times}, {args.encoder} hidden {args.hidden} blocks {args.blocks} dropout {args.dropout} lr {args.lr} "
          f"wd {args.weight_decay}, loss {args.loss}, {epochs} epochs, {seeds} seeds", flush=True)

    if args.command == "tune24":
        data = load_years(args.dataset, args.extras, range(2016, 2025), args.features, sequences, args.peers, args.lead)
        model, scores, test, width = fit_and_score(args, config, data, 2024, list(range(2016, 2023)), 2023, 20221220)
        m = day_metrics(test["date"], test["symbol"], scores.mean(axis=1), test["excess"][:, D1])
        result = {"name": args.name, "auc": float(np.nanmean(m["auc"])), "ic": float(np.nanmean(m["ic"])), "epochs": model.best_epochs, "inputs": width}
        print(json.dumps(result), flush=True)
        path = args.models / "tune_variants.json"
        existing = json.loads(path.read_text()) if path.exists() else {}
        existing[args.name] = result
        path.write_text(json.dumps(existing, indent=2))
        return

    args.out.mkdir(parents=True, exist_ok=True)
    first = min(args.years) - 8
    data = None
    for year in args.years:
        target = args.out / f"{args.name}_{year}.npz"
        if target.exists():
            print(f"{year}: already done", flush=True)
            continue
        if data is None:
            data = load_years(args.dataset, args.extras, range(first, max(args.years) + 1), args.features, sequences, args.peers, args.lead)
        model, scores, test, width = fit_and_score(args, config, data, year, list(range(year - 8, year - 1)), year - 1, (year - 2) * 10000 + 1220)
        np.savez(target, date=test["date"], symbol=test["symbol"], score=scores.astype(np.float32), excess=test["excess"][:, D1], z=test["z"][:, D1], best_epochs=np.array(model.best_epochs))
        print(f"{year}: {len(test['date']):,} test rows, {width} inputs, best epochs per seed {model.best_epochs}", flush=True)
        import torch

        del model
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
