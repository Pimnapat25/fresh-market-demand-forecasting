from datetime import date

import numpy as np
import polars as pl
import pytest

from demand_fc.baseline import previous_year
from demand_fc.config import apply_dry_run, load_config
from demand_fc.data import ID, TARGET, TS, zero_fill
from demand_fc.features import event_kernel
from demand_fc.pipeline import load_raw, prepare, run_evaluate, run_train
from demand_fc.postprocess import zero_below_history_min

CONFIGS = ["configs/problem1.yaml", "configs/problem2.yaml"]


def _dry_cfg(path, tmp_path):
    cfg = load_config(path)
    cfg["dry_run"]["output_dir"] = str(tmp_path / "out")
    return cfg


def test_signed_kernel_matches_original():
    k = event_kernel(15, signed=True)
    assert k.shape == (31,)
    assert k[15] == 1.0 and k[0] == pytest.approx(0.0625) and k[16] == pytest.approx(-0.9375)


def test_zero_fill_first_and_global():
    df = pl.DataFrame(
        {
            ID: ["a", "a", "b"],
            TS: [date(2024, 1, 1), date(2024, 1, 4), date(2024, 1, 3)],
            TARGET: [1.0, 2.0, 3.0],
        }
    )
    first = zero_fill(df, "first")
    assert first.filter(pl.col(ID) == "b").height == 2
    assert first[TARGET].sum() == 6.0
    assert zero_fill(df, "global").height == 8


def test_history_min_rule():
    hist = pl.DataFrame({ID: ["a", "a"], TS: [date(2024, 1, 1)] * 2, TARGET: [0.0, 10.0]})
    pred = pl.DataFrame(
        {ID: ["a", "a", "z"], TS: [date(2024, 2, 1)] * 3, "prediction": [7.0, 8.0, 5.0]}
    )
    out = zero_below_history_min(pred, hist, 0.75)["prediction"].to_list()
    assert out == [0.0, 8.0, 0.0]


def test_previous_year_lookup():
    daily = pl.DataFrame({ID: ["a"], TS: [date(2023, 3, 1)], TARGET: [4.0]})
    targets = pl.DataFrame({ID: ["a", "a"], TS: [date(2024, 3, 2), date(2024, 2, 1)]})
    out = previous_year(daily, targets).sort(TS)["prediction"].to_list()
    assert out == [0.0, 4.0]


@pytest.mark.parametrize("path", CONFIGS)
def test_prepare_synthetic(path, tmp_path):
    cfg = apply_dry_run(_dry_cfg(path, tmp_path))
    data = prepare(cfg, *load_raw(cfg, dry_run=True))
    assert data.dataset[ID].n_unique() == cfg["dry_run"]["n_series"]
    assert data.dataset.null_count().sum_horizontal().item() == 0
    assert set(cfg["features"]["known_covariates"]) <= set(data.dataset.columns)
    assert np.isfinite(data.dataset[TARGET].to_numpy()).all()


@pytest.mark.parametrize("path", CONFIGS)
def test_train_and_evaluate_dry_run(path, tmp_path):
    cfg = _dry_cfg(path, tmp_path)
    board = run_train(cfg, dry_run=True)
    assert board.height >= 1 and (board["val_mae"] >= 0).all()
    results = run_evaluate(cfg, dry_run=True)
    assert "PreviousYearBaseline" in results
    assert all(np.isfinite(r["mae"]) for r in results.values())
