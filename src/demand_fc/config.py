"""Config loading and seeding."""

from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML config into a dict."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_dry_run(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `cfg` with the small `dry_run` settings swapped in."""
    out = copy.deepcopy(cfg)
    dry = out["dry_run"]
    out["model"]["prediction_length"] = dry["prediction_length"]
    out["model"]["time_limit"] = dry["time_limit"]
    out["model"]["hyperparameters"] = dry["hyperparameters"]
    out["model"]["enable_ensemble"] = False
    out["paths"]["output_dir"] = dry["output_dir"]
    return out


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
