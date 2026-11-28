"""Turn the raw per-ticker parquet files into per-day files, with 2026 quarantined.

Output layout under `out_dir`:
    bars/date=YYYY-MM-DD.parquet           regular-session bars, all symbols, years < holdout
    holdout/bars/date=YYYY-MM-DD.parquet   the same for the holdout year onwards
    splits.parquet / holdout/splits.parquet
    split_candidates.parquet               every candidate split with the evidence, for review
"""

from __future__ import annotations

import datetime as dt
import shutil
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from snp500.splits import split_candidates

HOLDOUT_START = dt.date(2026, 1, 1)
SESSION_OPEN = dt.time(9, 30)
SESSION_CLOSE = dt.time(16, 0)
BAR_COLUMNS = ["symbol", "date", "minute", "open", "high", "low", "close", "vwap", "volume", "trade_count"]


def _regular_session(path: Path) -> pl.DataFrame:
    start = pl.col("start_ts").dt.replace_time_zone(None)
    return (
        pl.scan_parquet(path)
        .filter((start.dt.time() >= SESSION_OPEN) & (start.dt.time() < SESSION_CLOSE))
        .with_columns(
            minute=((start.dt.hour().cast(pl.Int32) - 9) * 60 + start.dt.minute().cast(pl.Int32) - 30).cast(pl.Int16),
            year=pl.col("date").dt.year(),
        )
        .select(*BAR_COLUMNS, "year")
        .collect()
    )


def ingest(raw_dir: Path, out_dir: Path) -> None:
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    staging = out_dir / "_staging"
    if staging.exists():
        shutil.rmtree(staging)

    # Stage 1: one pass per ticker file, split by year so stage 2 fits in memory.
    files = sorted(raw_dir.glob("*.parquet"))
    for i, path in enumerate(files, 1):
        # Empty raw files carry null-typed columns that the session filter cannot resolve.
        if pq.read_metadata(path).num_rows == 0:
            print(f"skipping empty file {path.name}")
            continue
        for (year,), part in _regular_session(path).partition_by("year", as_dict=True).items():
            year_dir = staging / f"year={year}"
            year_dir.mkdir(parents=True, exist_ok=True)
            part.drop("year").write_parquet(year_dir / path.name)
        if i % 50 == 0 or i == len(files):
            print(f"staged {i}/{len(files)} files")

    # Stage 2: one file per trading day.
    daily_parts = []
    for year_dir in sorted(staging.glob("year=*")):
        year = int(year_dir.name.removeprefix("year="))
        # A symbol can appear in more than one raw file; keep one row per (symbol, minute).
        bars = pl.read_parquet(year_dir / "*.parquet").unique(subset=["symbol", "date", "minute"], keep="first")
        root = out_dir / "holdout" / "bars" if dt.date(year, 1, 1) >= HOLDOUT_START else out_dir / "bars"
        root.mkdir(parents=True, exist_ok=True)
        for (date,), day in bars.partition_by("date", as_dict=True).items():
            day.sort("symbol", "minute").write_parquet(root / f"date={date}.parquet")
        daily_parts.append(
            bars.sort("minute").group_by("symbol", "date").agg(
                first_price=pl.col("open").first(),
                last_price=pl.col("close").last(),
                dollar_volume=(pl.col("vwap") * pl.col("volume")).sum(),
            )
        )
        print(f"{year}: {bars.height:,} bars, {bars['date'].n_unique()} days, {bars['symbol'].n_unique()} symbols")
    shutil.rmtree(staging, ignore_errors=True)

    if not daily_parts:
        return
    candidates = split_candidates(pl.concat(daily_parts))
    splits = candidates.filter("accepted").select("symbol", "date", "ratio")
    is_holdout = pl.col("date") >= HOLDOUT_START
    splits.filter(~is_holdout).write_parquet(out_dir / "splits.parquet")
    # Every candidate with its evidence, so rejected and borderline cases can be reviewed by hand.
    candidates.filter(~is_holdout).write_parquet(out_dir / "split_candidates.parquet")
    if (out_dir / "holdout").exists():
        splits.filter(is_holdout).write_parquet(out_dir / "holdout" / "splits.parquet")
    kept = candidates.filter(~is_holdout)
    print(f"splits before the holdout: {kept.filter('accepted').height} accepted, {kept.filter(~pl.col('accepted')).height} rejected")
