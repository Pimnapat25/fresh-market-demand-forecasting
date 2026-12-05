import importlib

import pytest

MODULES = [
    "demand_fc",
    "demand_fc.config",
    "demand_fc.data",
    "demand_fc.features",
    "demand_fc.baseline",
    "demand_fc.metrics",
    "demand_fc.postprocess",
    "demand_fc.synthetic",
    "demand_fc.pipeline",
    "demand_fc.model",
]


@pytest.mark.parametrize("name", MODULES)
def test_import(name):
    importlib.import_module(name)
