#!/usr/bin/env python
"""Publish the local processed-sample caches to the NAS (data/processed/samples/cache/, SHA-256 checked).

    python scripts/publish_cache.py              # every complete cache on this machine
Other machines then fetch them instead of rebuilding (src/features/store.py).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_config
from src.common.logging_utils import get_logger
from src.common.safe_io import local_scratch
from src.features.store import ProcessedStore

cfg = load_config()
log = get_logger("publish_cache", per_host=True)
cache = local_scratch() / "samples" / "cache"
for stats in sorted(cache.glob("*_T??_stats.json")):            # stats = cache complete
    season, T = re.match(r"(\w+)_T(\d\d)_stats.json", stats.name).groups()
    st = ProcessedStore(season, cfg["preprocessing"]["smoothing"], log=log.info)
    st.publish_to_nas(int(T))
log.info("all local caches published")
