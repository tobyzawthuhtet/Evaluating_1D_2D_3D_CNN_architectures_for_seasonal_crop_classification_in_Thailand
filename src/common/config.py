"""Configuration loading.

All YAML files in ``configs/`` are merged into one dict keyed by file stem
(``cfg["labels"]``, ``cfg["project"]`` ...). Relative paths are resolved
against the project root, so scripts can run from any working directory.
"""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def _setup_proj() -> None:
    # pyogrio ships its own GDAL whose PROJ search path is broken in some envs;
    # point it at pyproj's data dir (same proj.db rasterio/pyproj use).
    if "PROJ_DATA" not in os.environ:
        try:
            import pyproj

            os.environ["PROJ_DATA"] = pyproj.datadir.get_data_dir()
        except Exception:
            pass


_setup_proj()


def load_config(config_dir: str | Path | None = None) -> dict[str, Any]:
    config_dir = Path(config_dir) if config_dir else CONFIG_DIR
    cfg: dict[str, Any] = {}
    for f in sorted(config_dir.glob("*.yaml")):
        with open(f) as fh:
            cfg[f.stem] = yaml.safe_load(fh) or {}
    return cfg


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def ensure_dir(path: str | Path) -> Path:
    p = resolve(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
