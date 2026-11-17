#!/usr/bin/env python
"""Stage 04 - index the local NAS Sentinel-1/2 archives for the study period.

No data is copied: scenes are read in place by stage 05. Outputs
(data/interim/catalogue/):
  s2_scenes.parquet, s1_scenes.parquet   scene tables with instance / week
  weekly_coverage.csv                    scenes per (instance, week, sensor)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.acquisition.scene_catalogue import assign_weeks, index_s1, index_s2
from src.common.aoi import get_aoi_and_grid
from src.common.config import ensure_dir, load_config
from src.common.logging_utils import get_logger
from src.common.seasons import parse_instance_id

OUT = "data/interim/catalogue"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sensors", nargs="+", default=["s2", "s1"])
    args = ap.parse_args()

    cfg = load_config()
    log = get_logger("04_acquire_sentinel")
    _, grid = get_aoi_and_grid(cfg)
    seasons = cfg["labels"]["seasons"]
    instances = [parse_instance_id(i, seasons) for i in cfg["experiments"]["study"]["season_instances"]]
    start, end = min(i.start for i in instances), max(i.end for i in instances)
    out = ensure_dir(OUT)
    ds = cfg["data_sources"]
    summary = {"period": [str(start.date()), str(end.date())]}
    cov = []

    if "s2" in args.sensors:
        s2 = index_s2(ds["sentinel2"]["nas"]["roots"], grid, start, end)
        s2 = pd.concat([s2, assign_weeks(s2["sensing_time"], instances)], axis=1)
        s2.to_parquet(out / "s2_scenes.parquet")
        log.info(f"S2: {len(s2)} products on {s2.tile.nunique()} tiles "
                 f"({s2.attrs.get('n_reprocessed_dropped', 0)} re-processed duplicates dropped)")
        summary["s2"] = {"n_products": len(s2), "tiles": sorted(s2.tile.unique()),
                         "per_tile": s2.tile.value_counts().sort_index().to_dict(),
                         "baselines": s2.baseline.value_counts().sort_index().to_dict(),
                         "n_reprocessed_dropped": s2.attrs.get("n_reprocessed_dropped", 0)}
        c = s2.groupby(["instance", "week"]).agg(n=("path", "size"), n_dates=("sensing_time", lambda t: t.dt.date.nunique()))
        cov.append(c.assign(sensor="s2").reset_index())

    if "s1" in args.sensors:
        s1c = ds["sentinel1"]["nas"]
        roots = {int(k): v for k, v in s1c["roots"].items()}
        s1 = index_s1(roots, s1c.get("alt_roots", []), grid, start, end)
        s1 = pd.concat([s1, assign_weeks(s1["sensing_time"], instances)], axis=1)
        s1.to_parquet(out / "s1_scenes.parquet")
        log.info(f"S1: {len(s1)} slices ({s1['pass'].value_counts().to_dict()}); "
                 f"{s1.attrs.get('n_duplicate_names', 0)} duplicate names, {s1.attrs.get('n_unreadable', 0)} unreadable")
        summary["s1"] = {"n_slices": len(s1), "pass": s1["pass"].value_counts().to_dict(),
                         "platform": s1["platform"].value_counts().to_dict(),
                         "n_dates": int(s1.sensing_time.dt.date.nunique()),
                         "n_duplicate_names": s1.attrs.get("n_duplicate_names", 0),
                         "n_unreadable": s1.attrs.get("n_unreadable", 0)}
        c = s1.groupby(["instance", "week"]).agg(n=("path", "size"), n_dates=("sensing_time", lambda t: t.dt.date.nunique()))
        cov.append(c.assign(sensor="s1").reset_index())

    if cov:
        cv = pd.concat(cov).pivot_table(index=["instance", "week"], columns="sensor", values=["n", "n_dates"], fill_value=0)
        cv.columns = [f"{s}_{m}" for m, s in cv.columns]
        # every expected week, including empty ones
        full = pd.MultiIndex.from_tuples([(si.id, w) for si in instances for w in range(len(si.weekly_bins()))],
                                         names=["instance", "week"])
        cv = cv.reindex(full, fill_value=0)
        cv.to_csv(out / "weekly_coverage.csv")
        for col in [c for c in cv.columns if c.endswith("_n")]:
            summary[f"empty_weeks_{col[:2]}"] = int((cv[col] == 0).sum())
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info(json.dumps(summary, default=str))


if __name__ == "__main__":
    main()
