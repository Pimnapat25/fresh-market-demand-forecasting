"""End-to-end steps shared by scripts/train.py and scripts/evaluate.py."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from demand_fc.baseline import previous_year
from demand_fc.config import apply_dry_run, set_seed
from demand_fc.data import (
    TARGET,
    TS,
    aggregate_daily,
    filter_to_test,
    split_last_window,
    standardize,
    static_features,
    zero_fill,
)
from demand_fc.features import calendar_features
from demand_fc.metrics import mae
from demand_fc.postprocess import postprocess
from demand_fc.synthetic import make_synthetic


@dataclass
class Prepared:
    """Model-ready data for one problem."""

    daily: pl.DataFrame  # order days only, one row per (item_id, day)
    dataset: pl.DataFrame  # zero-filled series joined with known covariates
    static: pl.DataFrame | None
    calendar: pl.DataFrame  # known covariates per day, incl. dates after the history


def _read(path: str) -> pl.DataFrame:
    return pl.read_csv(path, infer_schema=False) if path.endswith(".csv") else pl.read_parquet(path)


def load_raw(cfg: dict, dry_run: bool) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Raw (history, test, calendar) frames: synthetic for a dry run, else from `cfg["paths"]`."""
    if dry_run:
        dry = cfg["dry_run"]
        return make_synthetic(cfg, dry["n_series"], dry["n_days"], cfg["seed"])
    paths = cfg["paths"]
    return _read(paths["history"]), _read(paths["test"]), _read(paths["calendar"])


def prepare(cfg: dict, history: pl.DataFrame, test: pl.DataFrame, calendar: pl.DataFrame):
    """Run the data prep steps in order and return a `Prepared` bundle."""
    prep, cols = cfg["prep"], cfg["columns"]
    history = standardize(history, cols, prep["strip_leading_zeros"])
    test = standardize(test, cols, prep["strip_leading_zeros"])
    history = filter_to_test(history, test, prep["pair_filter"]).with_columns(
        pl.col(TARGET).cast(pl.Float64)
    )
    daily = aggregate_daily(history, prep["daily_agg"])
    cal = calendar_features(calendar, cfg)
    dataset = zero_fill(daily, prep["zero_fill_start"])
    dataset = dataset.join(cal, on=TS, how="left").fill_null(0.0)
    return Prepared(daily, dataset, static_features(history, prep["static_columns"]), cal)


def _prepare_from_cfg(cfg: dict, dry_run: bool) -> tuple[dict, Prepared]:
    if dry_run:
        cfg = apply_dry_run(cfg)
    set_seed(cfg["seed"])
    return cfg, prepare(cfg, *load_raw(cfg, dry_run))


def run_train(cfg: dict, dry_run: bool = False, full: bool = False) -> pl.DataFrame:
    """Fit the configured models and return the validation leaderboard (MAE, lower is better).

    By default the last `prediction_length` days are kept out for `run_evaluate`.
    With `full=True` the models see all history (for the final forecast).
    """
    from demand_fc.model import fit_predictor, to_tsdf

    cfg, data = _prepare_from_cfg(cfg, dry_run)
    horizon = cfg["model"]["prediction_length"]
    train = data.dataset if full else split_last_window(data.dataset, horizon)[0]
    out_dir = Path(cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    predictor = fit_predictor(
        to_tsdf(train, data.static),
        cfg["model"],
        cfg["features"]["known_covariates"],
        out_dir / "predictor",
        cfg["seed"],
    )
    board = pl.from_pandas(predictor.leaderboard()[["model", "score_val"]]).select(
        "model", (-pl.col("score_val")).alias("val_mae")
    )
    (out_dir / "leaderboard.json").write_text(json.dumps(board.to_dicts(), indent=2))
    return board


def run_evaluate(cfg: dict, dry_run: bool = False) -> dict[str, dict[str, float]]:
    """Score every trained model and the previous-year baseline on the held-out last window.

    Reports MAE of the raw forecast and after post-processing.
    """
    from autogluon.timeseries import TimeSeriesPredictor

    from demand_fc.model import future_covariates, predict_models, to_tsdf

    cfg, data = _prepare_from_cfg(cfg, dry_run)
    horizon = cfg["model"]["prediction_length"]
    train, holdout = split_last_window(data.dataset, horizon)
    out_dir = Path(cfg["paths"]["output_dir"])
    predictor = TimeSeriesPredictor.load(str(out_dir / "predictor"))
    train_ts = to_tsdf(train, data.static)
    known = future_covariates(predictor, train_ts, data.calendar)
    preds = predict_models(predictor, train_ts, known)
    cutoff = train[TS].max()
    preds["PreviousYearBaseline"] = previous_year(data.daily.filter(pl.col(TS) <= cutoff), holdout)
    results = {
        name: {
            "mae": mae(holdout, pred),
            "mae_postprocessed": mae(holdout, postprocess(pred, train, cfg)),
        }
        for name, pred in preds.items()
    }
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    return results
