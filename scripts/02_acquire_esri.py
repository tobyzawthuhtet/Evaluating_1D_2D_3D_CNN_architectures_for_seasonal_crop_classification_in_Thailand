#!/usr/bin/env python
"""Stage 02 - build the working AOI / 10 m grid and acquire ESRI 10 m annual LULC.

ESRI years default to those required by the configured season instances
(the year containing each season mid-point, labels.esri_year_rule).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyproj import Transformer

from src.acquisition.esri_landcover import download_year
from src.common.aoi import get_aoi_and_grid
from src.common.config import ensure_dir, load_config
from src.common.logging_utils import get_logger
from src.common.seasons import parse_instance_id
from src.labels.merge_labels import esri_year_for


def required_esri_years(cfg) -> list[int]:
    lab = cfg["labels"]
    avail = cfg["data_sources"]["esri_landcover"]["available_years"]
    years = set()
    for sid in cfg["experiments"]["study"]["season_instances"]:
        y, _ = esri_year_for(parse_instance_id(sid, lab["seasons"]), avail)
        years.add(y)
    return sorted(years)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--years", type=int, nargs="*", help="override ESRI years")
    ap.add_argument("--rebuild-grid", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config()
    log = get_logger("02_acquire_esri")
    aoi, grid = get_aoi_and_grid(cfg, rebuild=args.rebuild_grid)
    log.info(f"grid {grid.crs} {grid.width}x{grid.height} px @ {grid.res} m, bounds={grid.bounds}")
    bbox = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True).transform_bounds(*grid.bounds)
    years = args.years or required_esri_years(cfg)
    log.info(f"ESRI years: {years}")
    out_dir = ensure_dir("data/raw/esri_landcover")
    src = cfg["data_sources"]["esri_landcover"]
    for y in years:
        prov = download_year(src, grid, bbox, y, out_dir / f"esri_lulc_{y}.tif", cfg["project"]["grid"]["tile_size"], log)
        log.info(f"ESRI {y}: items={[i['id'] for i in prov['items']]} counts={prov['pixel_counts']}")


if __name__ == "__main__":
    main()
