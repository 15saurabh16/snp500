"""Stock-split detection from unadjusted daily prices."""

from __future__ import annotations

import datetime as dt

import polars as pl

# Shares-multiplier per split. Values below 1 are reverse splits.
CANDIDATE_RATIOS = (
    1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 15.0, 20.0, 25.0, 50.0,
    1 / 2, 1 / 3, 1 / 4, 1 / 5, 1 / 8, 1 / 10, 1 / 15, 1 / 20,
)
TOLERANCE = 0.03
# A 3:2 split and a one-third overnight crash look the same in price. A crash multiplies dollar
# volume; a split mostly does not, so 3:2 candidates need near-normal volume.
MAX_DOLLAR_VOLUME_RATIO_3_FOR_2 = 2.0
# Larger clean ratios are almost always splits, and popular ones do draw extra volume, so only an
# extreme spike vetoes them.
MAX_DOLLAR_VOLUME_RATIO = 10.0
# A longer gap means the ticker stopped trading and came back, usually as a different company.
MAX_GAP_DAYS = 5
# Candidates the rules accept but that were market crashes, not splits.
KNOWN_NOT_SPLITS = {("DVN", dt.date(2020, 3, 9))}


def split_candidates(daily: pl.DataFrame, tolerance: float = TOLERANCE) -> pl.DataFrame:
    """Overnight price jumps near a clean split ratio, with the evidence used to accept them.

    `daily` has one row per (symbol, date) with `first_price`, `last_price` and `dollar_volume`
    for the regular session. `ratio` is the share multiplier taking effect on `date`.
    """
    jumps = (
        daily.sort("symbol", "date")
        .with_columns(
            prev_last=pl.col("last_price").shift(1).over("symbol"),
            gap_days=(pl.col("date") - pl.col("date").shift(1).over("symbol")).dt.total_days(),
            usual_dollar_volume=pl.col("dollar_volume").shift(1).rolling_median(20, min_samples=5).over("symbol"),
        )
        .filter(pl.col("prev_last").is_not_null() & (pl.col("first_price") > 0))
        .with_columns(
            raw=pl.col("prev_last") / pl.col("first_price"),
            dollar_volume_ratio=pl.col("dollar_volume") / pl.col("usual_dollar_volume"),
        )
        # Cheap pre-filter: a 3:2 split is the smallest move we look for.
        .filter((pl.col("raw") > 1.4) | (pl.col("raw") < 0.6))
    )
    nearest = pl.lit(None, dtype=pl.Float64)
    for ratio in CANDIDATE_RATIOS:
        nearest = (
            pl.when((pl.col("raw") / ratio - 1).abs() < tolerance)
            .then(pl.lit(ratio))
            .otherwise(nearest)
        )
    return (
        jumps.with_columns(ratio=nearest)
        .filter(pl.col("ratio").is_not_null())
        .with_columns(
            volume_limit=pl.when(pl.col("ratio") == 1.5)
            .then(MAX_DOLLAR_VOLUME_RATIO_3_FOR_2)
            .otherwise(MAX_DOLLAR_VOLUME_RATIO),
            known_not_split=pl.struct("symbol", "date").is_in(
                [{"symbol": s, "date": d} for s, d in KNOWN_NOT_SPLITS]
            ),
        )
        .with_columns(
            accepted=(pl.col("gap_days") <= MAX_GAP_DAYS)
            & ~pl.col("known_not_split")
            # No volume history (start of the data) is acceptable except for the ambiguous 3:2 case.
            & (pl.col("dollar_volume_ratio") < pl.col("volume_limit")).fill_null(pl.col("ratio") != 1.5)
        )
        .select("symbol", "date", "ratio", "raw", "dollar_volume_ratio", "gap_days", "accepted")
    )


def detect_splits(daily: pl.DataFrame, tolerance: float = TOLERANCE) -> pl.DataFrame:
    return split_candidates(daily, tolerance).filter("accepted").select("symbol", "date", "ratio")
