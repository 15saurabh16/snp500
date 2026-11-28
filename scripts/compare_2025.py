"""The 2025 comparison of the finalists, with the selection rule fixed in advance.

    uv run python scripts/compare_2025.py --data-dir DIR --models DIR --results walk_forward_check2025.json

Candidates: ridge, LightGBM and the LightGBM + MLP blend, each as the dollar-neutral and the
beta-neutral top/bottom 10% book, refitted on the eight years before 2025.

Rule: highest annualized Sharpe on 2025. If the top two are within 0.3, the plain LightGBM book
is chosen (best walk-forward record, simplest). 2023 is rerun only as a reproduction check.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from beta_diagnostic import market_returns, regress
from snp500.data import BarStore

CANDIDATES = [
    ("gbdt/daily_half_quantile", "LightGBM"), ("gbdt/daily_half_quantile_bn", "LightGBM, beta-neutral"),
    ("gbdt+mlp/daily_half_quantile", "Blend: LightGBM + MLP"), ("gbdt+mlp/daily_half_quantile_bn", "Blend, beta-neutral"),
    ("ridge/daily_half_quantile", "Ridge"), ("ridge/daily_half_quantile_bn", "Ridge, beta-neutral"),
]
REFERENCES = [("daily_reversal_5", "5-day reversal rule (baseline)"), ("buy_and_hold", "Buy and hold, month-end flat")]
DEFAULT = "gbdt/daily_half_quantile"
TIE = 0.3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--results", default="walk_forward_check2025.json")
    args = parser.parse_args()
    table = json.loads((args.models / args.results).read_text())

    print("Reproduction check on 2023 against the earlier walk-forward (Sharpe: now / earlier)")
    earlier = json.loads((args.models / "walk_forward_pnl.json").read_text())
    earlier.update({k: v for k, v in json.loads((args.models / "walk_forward_deep.json").read_text()).items() if k not in earlier})
    for key, label in CANDIDATES:
        if key in table and key in earlier and "2023" in table[key] and "2023" in earlier[key]:
            a, b = table[key]["2023"]["sharpe"], earlier[key]["2023"]["sharpe"]
            print(f"  {label:26} {a:>6.2f} / {b:>6.2f}  {'match' if abs(a - b) < 0.02 else 'DIFFERENT'}")
        else:
            print(f"  {label:26} no earlier value to compare")

    # Realised beta on 2025 from the daily P&L
    import csv
    market = market_returns(BarStore(args.data_dir), args.models / "market_returns_2025.csv", 2025, 2025)
    pnl: dict[str, dict] = {}
    for r in csv.DictReader((args.models / (Path(args.results).stem + "_daily_pnl.csv")).open()):
        if r["year"] == "2025":
            pnl.setdefault(r["strategy"], {})[r["date"]] = float(r["pnl"])
    betas = {}
    for key, series in pnl.items():
        dates = [d for d in sorted(series) if d in {str(k) for k in market}]
        y = np.array([series[d] for d in dates]) / 1e7
        x = np.array([market[__import__("datetime").date.fromisoformat(d)] for d in dates])
        betas[key] = regress(y, x)["beta"]

    print("\n2025: models refitted on 2017-2024, top/bottom 10% book, $10M, 1 bp costs")
    head = f"{'':32}{'P&L $':>12}{'ret cap %':>10}{'ret exp %':>10}{'Sharpe':>8}{'Calmar':>8}{'maxDD %':>8}{'turn/day':>9}{'beta':>7}"
    print(head)
    rows = {}
    for key, label in CANDIDATES + REFERENCES:
        m = table[key]["2025"]
        rows[key] = m
        print(f"{label:32}{m['pnl']:>12,.0f}{m['return_pct']:>10.1f}{m['return_on_exposure_pct']:>10.1f}{m['sharpe']:>8.2f}{m['calmar']:>8.2f}{m['max_drawdown_pct']:>8.1f}{m['turnover']:>9.2f}{betas.get(key, float('nan')):>7.2f}")

    ranked = sorted(CANDIDATES, key=lambda c: -rows[c[0]]["sharpe"])
    top, second = rows[ranked[0][0]]["sharpe"], rows[ranked[1][0]]["sharpe"]
    tied = top - second < TIE
    winner = DEFAULT if tied else ranked[0][0]
    print(f"\nRanking by Sharpe: " + ", ".join(f"{label} {rows[key]['sharpe']:.2f}" for key, label in ranked))
    print(f"Top two differ by {top - second:.2f} ({'within' if tied else 'outside'} {TIE}); rule picks: {dict(CANDIDATES)[winner]}")
    (args.models / "comparison_2025.json").write_text(json.dumps({"rows": rows, "betas": betas, "winner": winner, "tied": tied}, indent=2))


if __name__ == "__main__":
    main()
