#!/usr/bin/env python
"""Stage 03 - harmonise agricultural vector labels with ESRI land cover.

1. Standardise + validate reference vectors -> data/interim/vectors/reference_parcels.parquet
2. Class-mapping and season-eligibility tables
3. Per season instance: rasterise, fuse with ESRI, write label + provenance rasters
4. Automated validation, conflict diagnostics, figures, harmonisation report

--test-window X Y SIZE  runs on a SIZE x SIZE px sub-grid centred on (X, Y) in
the grid CRS (writes to data/interim/harmonized_labels_test) for quick checks.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# rasterio (GDAL) must be loaded before pyarrow (pulled in by pandas / geopandas): with pyarrow loaded first, the
# deflate-compressed tiled label writes corrupt the heap in the JUNO env (rasterio 1.4.3, GDAL 3.10.3, pyarrow 24;
# reproduced 2026-10-24, jobs 67548-67683).
import rasterio  # noqa: F401  (import order)
import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.windows import Window

from src.common.aoi import get_aoi_and_grid
from src.common.config import ensure_dir, load_config, resolve
from src.common.geom import union_geoms
from src.common.grid import Grid
from src.common.logging_utils import get_logger
from src.common.seasons import parse_instance_id
from src.labels import inspect_vectors as iv
from src.labels.harmonize_classes import class_mapping_table, class_tables, eligibility_table, standardise_vectors
from src.labels.merge_labels import esri_year_for, merge_season
from src.labels.validate_labels import validate_season
from src.visualization.data_diagnostics import plot_harmonization

PARCELS = "data/interim/vectors/reference_parcels.parquet"


def load_parcels(cfg, log, rebuild=False) -> gpd.GeoDataFrame:
    p = resolve(PARCELS)
    if p.exists() and not rebuild:
        return gpd.read_parquet(p)
    src = cfg["data_sources"]["agricultural_vectors"]
    gdf = iv.read_vector(resolve(src["path"]), encoding=src.get("encoding"))
    geo_rep, repaired = iv.geometry_checks(gdf)
    log.info(f"geometry repair: {geo_rep['n_invalid']} invalid -> {geo_rep['n_still_invalid_after_repair']}")
    gdf = gdf.set_geometry(repaired)
    std = standardise_vectors(gdf, cfg["labels"], cfg["project"]["grid"]["crs"])
    bad = std.geometry.is_empty | std.geometry.isna()
    std["geometry_ok"] = ~bad.to_numpy()
    ensure_dir(p.parent)
    std.to_parquet(p)
    log.info(f"standardised parcels -> {p} ({len(std):,})")
    return std


def sub_grid(grid: Grid, x: float, y: float, size: int) -> Grid:
    c = int((x - grid.xmin) // grid.res) - size // 2
    r = int((grid.ymax - y) // grid.res) - size // 2
    return Grid(grid.crs, grid.res, grid.xmin + c * grid.res, grid.ymax - r * grid.res, size, size)


def pick_zoom_window(season_dir: Path, grid: Grid, size: int = 600) -> Window:
    """Window (in this grid) with the most distinct labelled classes, for figures."""
    import rasterio

    with rasterio.open(season_dir / "labels.tif") as s:
        dec = 25
        small = s.read(1, out_shape=(s.height // dec, s.width // dec))
    k = max(1, size // dec)
    best, best_rc = -1, (0, 0)
    for r in range(0, small.shape[0] - k, max(1, k // 2)):
        for c in range(0, small.shape[1] - k, max(1, k // 2)):
            blk = small[r:r + k, c:c + k]
            score = len(set(np.unique(blk).tolist()) - {0, 255}) + 0.001 * (blk > 0).mean()
            if score > best:
                best, best_rc = score, (r, c)
    return Window(best_rc[1] * dec, best_rc[0] * dec, size, size)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--instances", nargs="*")
    ap.add_argument("--test-window", nargs=3, type=float, metavar=("X", "Y", "SIZE"))
    ap.add_argument("--workers", type=int)
    ap.add_argument("--rebuild-parcels", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config()
    lab = cfg["labels"]
    log = get_logger("03_harmonize_labels")
    aoi, grid = get_aoi_and_grid(cfg)
    aoi_geom = union_geoms(list(aoi.to_crs(grid.crs).geometry.values))
    tile = cfg["project"]["grid"]["tile_size"]
    out_root = ensure_dir("data/interim/harmonized_labels")
    rep_dir = ensure_dir(Path(cfg["project"]["paths"]["reports"]) / "labels")
    if args.test_window:
        x, y, size = args.test_window
        grid = sub_grid(grid, x, y, int(size))
        tile = min(tile, 1024)
        out_root = ensure_dir("data/interim/harmonized_labels_test")
        rep_dir = ensure_dir(out_root / "_reports")
        log.info(f"TEST sub-grid {grid.width}x{grid.height} at {grid.bounds}")

    parcels = load_parcels(cfg, log, args.rebuild_parcels)
    parcels = parcels[parcels.geometry_ok].reset_index(drop=True)
    if args.test_window:
        b = grid.bounds
        parcels = parcels.cx[b[0] - 100: b[2] + 100, b[1] - 100: b[3] + 100].reset_index(drop=True)
    classes = class_tables(lab)
    class_mapping_table(parcels, lab).to_csv(rep_dir / "class_mapping.csv", index=False)

    instance_ids = args.instances or cfg["experiments"]["study"]["season_instances"]
    instances = [parse_instance_id(s, lab["seasons"]) for s in instance_ids]
    eligibility_table(parcels, instances, lab).to_csv(rep_dir / "season_eligibility.csv", index=False)

    avail = cfg["data_sources"]["esri_landcover"]["available_years"]
    summary = {}
    for si in instances:
        ey, mism = esri_year_for(si, avail)
        esri_path = resolve(f"data/raw/esri_landcover/esri_lulc_{ey}.tif")
        if not esri_path.exists():
            raise FileNotFoundError(f"{esri_path} missing - run scripts/02_acquire_esri.py first")
        sd = out_root / si.id
        log.info(f"{si.id}: [{si.start.date()}, {si.end.date()}) ESRI {ey}{' (MISMATCH)' if mism else ''}")
        prov = merge_season(si, parcels, grid, esri_path, ey, mism, lab, sd, tile,
                            args.workers or cfg["project"]["compute"]["n_workers"], log, aoi_geom=aoi_geom)
        checks = validate_season(sd, grid, parcels, lab, classes.code.tolist(), tile)
        (sd / "validation.json").write_text(json.dumps(checks, indent=2))
        failed = [k for k, v in checks.items() if not v["passed"]]
        log.info(f"{si.id}: validation {'PASSED' if not failed else 'FAILED: ' + str(failed)}")

        rs = pd.read_parquet(sd / "record_stats.parquet")
        conf = rs[(rs.px_multi_class_conflict > 0) | (rs.px_esri_water > 0) | (rs.px_esri_built > 0)].copy()
        conf["frac_esri_built"] = conf.px_esri_built / conf.px_total.clip(lower=1)
        conf["frac_esri_water"] = conf.px_esri_water / conf.px_total.clip(lower=1)
        conf.sort_values("px_total", ascending=False).to_csv(sd / "conflict_diagnostics.csv", index=False)

        plot_harmonization(sd, classes, rep_dir / f"harmonization_{si.id}_overview", title=f"{si.id} - full extent")
        win = pick_zoom_window(sd, grid, size=min(600, grid.width))
        plot_harmonization(sd, classes, rep_dir / f"harmonization_{si.id}_zoom", window=win,
                           title=f"{si.id} - zoom {win.width * grid.res / 1000:.0f} km")
        summary[si.id] = {"provenance": prov, "validation_failed": failed,
                          "class_distribution": pd.read_csv(sd / "class_distribution.csv").to_dict("records"),
                          "n_conflict_records": int(len(conf))}
    (rep_dir / "harmonization_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info(f"summary -> {rep_dir}")


if __name__ == "__main__":
    main()
