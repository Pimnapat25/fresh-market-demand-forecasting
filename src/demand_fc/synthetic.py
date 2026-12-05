"""Synthetic raw files with the same schema as the private data, for dry runs and tests."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl


def make_synthetic(
    cfg: dict, n_series: int, n_days: int, seed: int
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Return (history, test, calendar) frames with intermittent daily orders.

    Two extra (customer, product) pairs exist only in the history, so the pair filter
    has something to drop. Keys get leading zeros, like the raw files.
    """
    rng = np.random.default_rng(seed)
    cols = cfg["columns"]
    start = date(2024, 1, 1)
    horizon = cfg["model"]["prediction_length"]
    rows = []
    for i in range(n_series + 2):
        customer, product = f"00{100 + i % 7}", f"000{500 + i}"
        first = int(rng.integers(0, 20))
        level = rng.uniform(5, 50)
        for d in range(first, n_days):
            weekly = 1.0 + 0.5 * np.sin(2 * np.pi * d / 7)
            if rng.random() < 0.6:
                qty = max(0.5, rng.normal(level * weekly, level * 0.2))
                row = {
                    cols["customer"]: customer,
                    cols["product"]: product,
                    cols["date"]: start + timedelta(days=d),
                    cols["target"]: float(qty),
                }
                row.update({c: f"g{i % 3}" for c in cfg["prep"]["static_columns"]})
                rows.append(row)
    history = pl.DataFrame(rows)
    test = pl.DataFrame(
        [
            {
                cols["customer"]: f"00{100 + i % 7}",
                cols["product"]: f"000{500 + i}",
                cols["date"]: start + timedelta(days=n_days + h),
            }
            for i in range(n_series)
            for h in range(horizon)
        ]
    )
    n_cal = n_days + horizon + 30
    calendar = pl.DataFrame(
        {cols["calendar_date"]: [start + timedelta(days=d) for d in range(n_cal)]}
        | {
            c: [("event" if rng.random() < 0.05 else None) for _ in range(n_cal)]
            for c in cfg["features"]["event_columns"]
        },
        schema_overrides={c: pl.Utf8 for c in cfg["features"]["event_columns"]},
    )
    return history, test, calendar
