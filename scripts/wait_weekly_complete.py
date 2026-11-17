#!/usr/bin/env python
"""Exit 0 once every week that has scenes in the catalogue has a weekly composite
for the given sensors (written by any machine); exit 1 otherwise.

    python scripts/wait_weekly_complete.py s2 s1        # check once
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def missing(sensor: str) -> list[str]:
    cat = pd.read_parquet(ROOT / f"data/interim/catalogue/{sensor}_scenes.parquet").dropna(subset=["instance"])
    weeks = cat[["instance", "week"]].drop_duplicates()
    return [f"{i}/w{int(w):02d}" for i, w in weeks.itertuples(index=False)
            if not (ROOT / f"data/interim/weekly/{sensor}/{i}/w{int(w):02d}.tif").exists()]


if __name__ == "__main__":
    miss = {s: missing(s) for s in (sys.argv[1:] or ["s2", "s1"])}
    print({s: len(m) for s, m in miss.items()}, flush=True)
    sys.exit(0 if not any(miss.values()) else 1)
