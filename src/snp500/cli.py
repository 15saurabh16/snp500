from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from snp500.data import BarStore
from snp500.ingest import ingest
from snp500.baselines import BASELINES
from snp500.dataset import WARMUP_DAYS, build_dataset
from snp500.metrics import by_year, compute_metrics
from snp500.sim import SimConfig, simulate_many
from snp500.runtime import ensure_single_openmp
from snp500.spec import load_strategy
from snp500.strategies import REGISTRY as SANITY

REGISTRY = {**SANITY, **BASELINES}


def _flatten(value: str) -> str | int:
    return value if value in ("month", "week") else int(value)


def main() -> None:
    ensure_single_openmp()
    parser = argparse.ArgumentParser(prog="snp500")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="raw per-ticker parquet -> per-day files, holdout quarantined")
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)

    p = sub.add_parser("evaluate", help="backtest strategies and print metrics")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--start", type=dt.date.fromisoformat, required=True)
    p.add_argument("--end", type=dt.date.fromisoformat, required=True)
    p.add_argument("--strategy", nargs="+", required=True, help=f"a spec .json file, or one of: {', '.join(sorted(REGISTRY))}")
    p.add_argument("--warmup-days", type=int, default=WARMUP_DAYS + 5, help="earlier sessions read to build history; not traded")
    p.add_argument("--capital", type=float, default=10_000_000)
    p.add_argument("--cost-bps", type=float, default=1.0)
    p.add_argument("--flatten-every", type=_flatten, default="month", help="month, week, or N trading days")
    p.add_argument("--allow-holdout", action="store_true", help="permit reading 2026 data")
    p.add_argument("--by-year", action="store_true", help="print a per-year table instead of one summary")
    p.add_argument("--json", type=Path, help="also write metrics to this file")
    p.add_argument("--daily-csv", type=Path, help="also write each strategy's daily P&L to this file")

    p = sub.add_parser("build-dataset", help="features and forward returns for model training")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--start", type=dt.date.fromisoformat, required=True)
    p.add_argument("--end", type=dt.date.fromisoformat, required=True)
    p.add_argument("--allow-holdout", action="store_true")
    p.add_argument("--sequences-at", choices=["daily", "all"], default="daily", help="decision times that get the 60-day history")

    args = parser.parse_args()
    if args.command == "ingest":
        ingest(args.raw_dir, args.out_dir)
        return
    store = BarStore(args.data_dir, allow_holdout=args.allow_holdout)
    if args.command == "build-dataset":
        build_dataset(store, args.start, args.end, args.out_dir, sequences_at=args.sequences_at)
        return

    config = SimConfig(cost_bps=args.cost_bps, flatten_every=args.flatten_every)
    strategies = {}
    for name in args.strategy:
        if name in REGISTRY:
            strategies[name] = REGISTRY[name](args.capital)
        else:
            strategies[Path(name).stem] = load_strategy(Path(name), args.capital)
    warmup = max([args.warmup_days] + [getattr(s.signal, "warmup_days", 0) for s in strategies.values() if hasattr(s, "signal")])
    first = store.days_before(args.start, warmup)
    results = simulate_many(store.panels(first, args.end), strategies, config, trade_from=args.start)
    table = {name: compute_metrics(result, args.capital) for name, result in results.items()}
    if args.daily_csv:
        names = list(results)
        lines = ["date," + ",".join(names)]
        for i, date in enumerate(results[names[0]].dates):
            lines.append(f"{date}," + ",".join(f"{results[n].pnl[i]:.2f}" for n in names))
        args.daily_csv.write_text("\n".join(lines) + "\n")

    if args.by_year:
        yearly = {
            name: {year: compute_metrics(part, args.capital) for year, part in by_year(result).items()}
            for name, result in results.items()
        }
        years = sorted({year for per_year in yearly.values() for year in per_year})
        width = max(len(name) for name in yearly)
        views = [
            ("annualized Sharpe, after costs", lambda m: m["sharpe_annualized"], ".2f"),
            ("return on capital, after costs (%)", lambda m: 100 * m["return_on_capital"], ".1f"),
            ("return on capital, before costs (%)", lambda m: 100 * (m["pnl"] + m["costs"]) / args.capital, ".1f"),
        ]
        for title, value, fmt in views:
            print(f"\n{title}")
            print(f"{'':{width}}  " + "  ".join(f"{year:>6}" for year in years) + f"  {'all':>6}")
            for name, per_year in yearly.items():
                cells = [f"{value(per_year[year]):>6{fmt}}" if year in per_year else f"{'':>6}" for year in years]
                print(f"{name:{width}}  " + "  ".join(cells) + f"  {value(table[name]):>6{fmt}}")
        table = {name: {"all": table[name], **{str(y): m for y, m in yearly[name].items()}} for name in table}
    else:
        keys = list(next(iter(table.values())))
        width = max(len(k) for k in keys)
        print(f"{'':{width}}  " + "  ".join(f"{n:>16}" for n in table))
        for k in keys:
            cells = []
            for n in table:
                v = table[n][k]
                cells.append(f"{v:>16,.0f}" if abs(v) >= 1000 or k == "days" else f"{v:>16.4f}")
            print(f"{k:{width}}  " + "  ".join(cells))
    if args.json:
        args.json.write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
