"""Polars data prep: key cleanup, pair filtering, daily aggregation, zero-filling."""

from __future__ import annotations

from datetime import date, timedelta

import polars as pl

ID = "item_id"
TS = "timestamp"
TARGET = "target"


def standardize(df: pl.DataFrame, columns: dict[str, str], strip_zeros: bool) -> pl.DataFrame:
    """Rename raw columns to customer/product/timestamp/target and add `item_id`."""
    rename = {columns["customer"]: "customer", columns["product"]: "product", columns["date"]: TS}
    if columns["target"] in df.columns:
        rename[columns["target"]] = TARGET
    out = df.rename(rename)
    ts = pl.col(TS).str.to_date() if out.schema[TS] == pl.Utf8 else pl.col(TS).cast(pl.Date)
    out = out.with_columns(
        pl.col("customer").cast(pl.Utf8), pl.col("product").cast(pl.Utf8), ts.alias(TS)
    )
    if strip_zeros:
        out = out.with_columns(
            pl.col("customer").str.strip_chars_start("0"),
            pl.col("product").str.strip_chars_start("0"),
        )
    return out.with_columns(pl.concat_str(["customer", "product"], separator="+").alias(ID))


def filter_to_test(history: pl.DataFrame, test: pl.DataFrame, mode: str) -> pl.DataFrame:
    """Keep history rows that can be scored.

    `pairs`: the (customer, product) pair is in the test file.
    `products`: the product appears somewhere in the test file (any customer).
    """
    if mode == "pairs":
        return history.join(test.select(ID).unique(), on=ID, how="semi")
    if mode == "products":
        return history.filter(pl.col("product").is_in(test["product"].unique().implode()))
    raise ValueError(f"unknown pair_filter: {mode}")


def aggregate_daily(df: pl.DataFrame, how: str) -> pl.DataFrame:
    """One row per (item_id, day); several orders on one day are combined with `how`."""
    agg = getattr(pl.col(TARGET), how)()
    return df.group_by([ID, TS]).agg(agg.alias(TARGET)).sort([ID, TS])


def zero_fill(df: pl.DataFrame, start: str, end: date | None = None) -> pl.DataFrame:
    """Add a row for every missing day with target 0.

    `start="first"`: each series starts at its own first order.
    `start="global"`: every series starts at the first date in the data.
    The grid is built in one expression instead of a per-series loop.
    """
    end = end or df[TS].max()
    if start == "first":
        bounds = df.group_by(ID).agg(pl.col(TS).min().alias("start"))
    elif start == "global":
        bounds = df.select(ID).unique().with_columns(pl.lit(df[TS].min()).alias("start"))
    else:
        raise ValueError(f"unknown zero_fill_start: {start}")
    grid = (
        bounds.with_columns(pl.date_ranges("start", pl.lit(end), interval="1d").alias(TS))
        .explode(TS)
        .drop("start")
    )
    return (
        grid.join(df, on=[ID, TS], how="left")
        .with_columns(pl.col(TARGET).fill_null(0.0).cast(pl.Float64))
        .sort([ID, TS])
    )


def static_features(history: pl.DataFrame, columns: list[str]) -> pl.DataFrame | None:
    """One row per item_id with its categorical attributes (first value seen in time)."""
    if not columns:
        return None
    return (
        history.sort(TS)
        .select([ID, *columns])
        .unique(subset=ID, keep="first", maintain_order=True)
        .with_columns(pl.col(c).cast(pl.Utf8) for c in columns)
    )


def split_last_window(df: pl.DataFrame, days: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split off the last `days` days of every series as a holdout."""
    cutoff = df[TS].max() - timedelta(days=days)
    return df.filter(pl.col(TS) <= cutoff), df.filter(pl.col(TS) > cutoff)
