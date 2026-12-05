"""Rule-based baseline: what the same customer ordered on the same date last year."""

from __future__ import annotations

import polars as pl

from demand_fc.data import ID, TARGET, TS


def previous_year(daily: pl.DataFrame, targets: pl.DataFrame) -> pl.DataFrame:
    """For each (item_id, timestamp) in `targets`, take the daily order on the same date one
    year earlier, or the latest order day before it. No earlier order gives 0.

    `daily` holds order days only (before zero-filling).
    """
    left = targets.select(ID, TS).with_columns(pl.col(TS).dt.offset_by("-1y").alias("prev_date"))
    right = daily.select(ID, pl.col(TS).alias("prev_date"), TARGET).sort("prev_date")
    joined = left.sort("prev_date").join_asof(
        right, on="prev_date", by=ID, strategy="backward", check_sortedness=False
    )
    return joined.select(ID, TS, pl.col(TARGET).fill_null(0.0).alias("prediction"))
