"""Evaluation metric."""

from __future__ import annotations

import polars as pl

from demand_fc.data import ID, TARGET, TS


def mae(truth: pl.DataFrame, pred: pl.DataFrame) -> float:
    """MAE over the (item_id, timestamp) rows in `truth`; a missing forecast counts as 0."""
    joined = truth.select(ID, TS, TARGET).join(pred, on=[ID, TS], how="left")
    err = (pl.col(TARGET) - pl.col("prediction").fill_null(0.0)).abs()
    return float(joined.select(err.mean()).item())
