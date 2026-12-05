"""Thin wrapper around AutoGluon's TimeSeriesPredictor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

from demand_fc.data import ID, TARGET, TS


def to_tsdf(df: pl.DataFrame, static: pl.DataFrame | None = None) -> TimeSeriesDataFrame:
    """Convert a long polars frame (item_id, timestamp, ...) to a TimeSeriesDataFrame."""
    pdf = df.to_pandas()
    pdf[TS] = pdf[TS].astype("datetime64[ns]")
    static_pdf = static.to_pandas() if static is not None else None
    return TimeSeriesDataFrame.from_data_frame(
        pdf, id_column=ID, timestamp_column=TS, static_features_df=static_pdf
    )


def fit_predictor(
    train: TimeSeriesDataFrame, model_cfg: dict[str, Any], known: list[str], path: Path, seed: int
) -> TimeSeriesPredictor:
    """Fit every model listed in `model_cfg["hyperparameters"]`.

    AutoGluon holds out the last `prediction_length` days of each series for validation
    and reports MAE on that window (with a flipped sign).
    """
    predictor = TimeSeriesPredictor(
        prediction_length=model_cfg["prediction_length"],
        target=TARGET,
        eval_metric=model_cfg["eval_metric"],
        known_covariates_names=known,
        freq=model_cfg["freq"],
        path=str(path),
    )
    return predictor.fit(
        train,
        hyperparameters=model_cfg["hyperparameters"],
        enable_ensemble=model_cfg["enable_ensemble"],
        time_limit=model_cfg["time_limit"],
        random_seed=seed,
    )


def future_covariates(
    predictor: TimeSeriesPredictor, data: TimeSeriesDataFrame, calendar: pl.DataFrame
) -> TimeSeriesDataFrame:
    """Known covariates for the `prediction_length` days after each series ends."""
    future = pl.from_pandas(predictor.make_future_data_frame(data)).with_columns(
        pl.col(TS).cast(pl.Date)
    )
    future = future.join(calendar, on=TS, how="left").fill_null(0.0)
    return to_tsdf(future)


def predict_models(
    predictor: TimeSeriesPredictor, data: TimeSeriesDataFrame, known: TimeSeriesDataFrame | None
) -> dict[str, pl.DataFrame]:
    """Mean forecast of every trained model as (item_id, timestamp, prediction)."""
    out = {}
    for name in predictor.model_names():
        pred = predictor.predict(data, known_covariates=known, model=name)
        frame = pl.from_pandas(pred["mean"].reset_index())
        out[name] = frame.select(
            pl.col(ID).cast(pl.Utf8),
            pl.col(TS).cast(pl.Date),
            pl.col("mean").alias("prediction"),
        )
    return out
