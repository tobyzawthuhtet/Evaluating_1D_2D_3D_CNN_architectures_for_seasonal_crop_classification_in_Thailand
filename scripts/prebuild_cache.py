#!/usr/bin/env python
"""Pre-build the processed-sample cache (src/features/store.py) ahead of training.

    python scripts/prebuild_cache.py --seasons hot wet            # full-season T (Experiment A/C/E)
    python scripts/prebuild_cache.py --seasons cool --T 1 2 4 6   # truncated T' (Experiments B/D)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_config
from src.common.logging_utils import get_logger
from src.features.store import ProcessedStore

ap = argparse.ArgumentParser()
ap.add_argument("--seasons", nargs="+", default=["cool", "hot", "wet"])
ap.add_argument("--T", nargs="+", type=int, help="truncation lengths (default: full season)")
a = ap.parse_args()
cfg = load_config()
log = get_logger("prebuild_cache", per_host=True)
ts = cfg["preprocessing"]["temporal"]["timesteps"]
for season in a.seasons:
    st = ProcessedStore(season, cfg["preprocessing"]["smoothing"], log=log.info)
    for T in (a.T or [ts[season]]):
        st.ensure(T)
        log.info(f"{season} T={T}: cache ready")
