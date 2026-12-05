"""Calendar features: smoothed event signals and cyclical date encodings."""

from __future__ import annotations

import numpy as np
import polars as pl

from demand_fc.data import TS


def event_kernel(half_width: int, signed: bool) -> np.ndarray:
    """Ramp kernel of length 2 * half_width + 1 with peak 1.

    `signed=False`: symmetric triangle, the event spreads to the days before and after.
    `signed=True`: the side that lands on the days after the event is negated, so the
    signal ramps up before an event and turns negative after it.
    """
    up = np.arange(1, half_width + 1)
    down = np.arange(half_width, 0, -1)
    kernel = np.concatenate([up, [half_width + 1], -down if signed else down]).astype(float)
    return kernel / kernel.max()


def event_features(
    calendar: pl.DataFrame, date_col: str, columns: list[str], kernel: str, half_width: int
) -> pl.DataFrame:
    """Turn event-name columns into 0/1 flags per day, then optionally smooth them."""
    flags = calendar.select(
        pl.col(date_col).cast(pl.Date).alias(TS),
        *[
            (pl.col(c).is_not_null() & (pl.col(c).cast(pl.Utf8).str.strip_chars() != ""))
            .cast(pl.Float64)
            .fill_null(0.0)
            .alias(c)
            for c in columns
        ],
    )
    days = pl.DataFrame({TS: pl.date_range(flags[TS].min(), flags[TS].max(), "1d", eager=True)})
    flags = days.join(flags, on=TS, how="left").fill_null(0.0).sort(TS)
    if kernel == "none":
        return flags
    k = event_kernel(half_width, signed=kernel == "signed")
    return flags.with_columns(
        pl.Series(c, np.convolve(flags[c].to_numpy(), k, mode="same")) for c in columns
    )


def cyclical_calendar(df: pl.DataFrame) -> pl.DataFrame:
    """Add sin/cos encodings of month, day of month and weekday, plus the weekday index."""
    ts = pl.col(TS)
    two_pi = 2 * np.pi
    return df.with_columns(
        (ts.dt.month() * (two_pi / 12)).sin().alias("month_sin"),
        (ts.dt.month() * (two_pi / 12)).cos().alias("month_cos"),
        (ts.dt.day() * (two_pi / 31)).sin().alias("day_sin"),
        (ts.dt.day() * (two_pi / 31)).cos().alias("day_cos"),
        (ts.dt.weekday() * (two_pi / 7)).sin().alias("weekday_sin"),
        (ts.dt.weekday() * (two_pi / 7)).cos().alias("weekday_cos"),
        ts.dt.weekday().cast(pl.Float64).alias("weekday"),
    )


def calendar_features(calendar: pl.DataFrame, cfg: dict) -> pl.DataFrame:
    """All known-in-advance features, one row per day of the calendar file."""
    feats = cfg["features"]
    out = event_features(
        calendar,
        cfg["columns"]["calendar_date"],
        feats["event_columns"],
        feats["event_kernel"],
        feats["kernel_half_width"],
    )
    if feats["cyclical_calendar"]:
        out = cyclical_calendar(out)
    return out.select([TS, *feats["known_covariates"]])
