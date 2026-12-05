"""Rules applied to raw forecasts before submission."""

from __future__ import annotations

import polars as pl

from demand_fc.data import ID, TARGET


def zero_below(pred: pl.DataFrame, threshold: float) -> pl.DataFrame:
    """Set forecasts under `threshold` (including negatives) to 0."""
    p = pl.col("prediction")
    return pred.with_columns(pl.when(p < threshold).then(0.0).otherwise(p).alias("prediction"))


def zero_below_history_min(pred: pl.DataFrame, history: pl.DataFrame, ratio: float) -> pl.DataFrame:
    """Set a forecast to 0 when it is <= `ratio` x the item's smallest past order.

    A forecast far below anything the customer has ever ordered is more likely a
    no-order day. Items with no past order get 0, as in the original run.
    """
    mins = (
        history.filter(pl.col(TARGET) > 0).group_by(ID).agg(pl.col(TARGET).min().alias("min_order"))
    )
    p = pl.col("prediction")
    return (
        pred.join(mins, on=ID, how="left")
        .with_columns(pl.col("min_order").fill_null(float("inf")))
        .with_columns(
            pl.when(p <= pl.col("min_order") * ratio).then(0.0).otherwise(p).alias("prediction")
        )
        .drop("min_order")
    )


def postprocess(pred: pl.DataFrame, history: pl.DataFrame, cfg: dict) -> pl.DataFrame:
    """Apply the rules enabled in `cfg["postprocess"]`, in the original order."""
    rules = cfg["postprocess"]
    if rules["zero_below"] is not None:
        pred = zero_below(pred, rules["zero_below"])
    if rules["min_ratio"] is not None:
        pred = zero_below_history_min(pred, history, rules["min_ratio"])
    return pred
