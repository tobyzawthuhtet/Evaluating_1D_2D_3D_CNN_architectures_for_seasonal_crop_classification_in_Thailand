#!/usr/bin/env python
"""Stage 01 - inspect every supplied agricultural vector file.

Outputs (outputs/diagnostics/vector_inspection/<file-stem>/):
  inspection.json            full machine-readable report
  candidate_fields.json      inferred semantic-field candidates
  class_distribution.csv     original class names x crop year
  temporal_coverage.csv      planting / harvest month counts
  area_distribution.csv      parcel-area percentiles per class
  overlap_pairs_sample.csv   sample of overlapping polygon pairs
  reference_polygons_map.png overview map + zoom of the polygons
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.common.config import ensure_dir, load_config, resolve
from src.common.logging_utils import get_logger
from src.labels import inspect_vectors as iv
from src.labels.harmonize_classes import standardise_vectors
from src.visualization.data_diagnostics import plot_reference_polygons


def inspect_file(path: Path, cfg: dict, log, run_overlaps: bool = True) -> dict:
    lab = cfg["labels"]
    f = lab["vector_fields"]
    out_dir = ensure_dir(Path(cfg["project"]["paths"]["diagnostics"]) / "vector_inspection" / path.stem)
    t0 = time.time()
    info = iv.pyogrio.read_info(path) if path.suffix.lower() not in {".parquet", ".geoparquet"} else {}
    gdf = iv.read_vector(path, encoding=cfg["data_sources"]["agricultural_vectors"].get("encoding"))
    log.info(f"{path.name}: {len(gdf):,} features read in {time.time() - t0:.0f}s, CRS={gdf.crs}")

    rep: dict = {"file": str(path), "resolved": str(path.resolve()), "driver": info.get("driver"),
                 "declared_encoding": info.get("encoding"), "crs": str(gdf.crs),
                 "total_bounds_native": [float(v) for v in gdf.total_bounds]}
    rep.update(iv.basic_profile(gdf))
    log.info(f"duplicates: attr={rep['n_duplicate_attribute_rows']}, geom={rep['n_duplicate_geometries']}")

    cand = iv.infer_candidate_fields(gdf)
    iv.write_json(cand, out_dir / "candidate_fields.json")
    rep["candidate_fields"] = {k: [c["column"] for c in v] for k, v in cand.items()}

    # Garbled text detection (characters lost during an encoding conversion)
    garbled = {c: float(gdf[c].astype(str).str.fullmatch(r"\?+").mean())
               for c in gdf.columns if c != "geometry" and gdf[c].dtype == object}
    rep["garbled_text_columns"] = {c: round(v, 3) for c, v in garbled.items() if v > 0.5}

    geo_rep, repaired = iv.geometry_checks(gdf)
    rep["geometry"] = geo_rep
    gdf = gdf.set_geometry(repaired)
    log.info(f"geometry: {geo_rep['n_invalid']} invalid -> {geo_rep['n_still_invalid_after_repair']} after repair")

    # original class names (and codes if a code-like column exists)
    cls_col = f["crop_name"]
    rep["original_classes"] = gdf[cls_col].value_counts(dropna=False).to_dict()
    if f.get("crop_group"):
        rep["crop_group_by_class"] = (gdf.groupby(cls_col)[f["crop_group"]].agg(lambda s: sorted(s.unique().tolist()))
                                      .to_dict())

    std = standardise_vectors(gdf, lab, cfg["project"]["grid"]["crs"])
    rep["bounds_wgs84"] = [float(v) for v in std.to_crs(4326).total_bounds]
    rep["bounds_grid_crs"] = [float(v) for v in std.total_bounds]
    rep["crop_years_ce"] = std.crop_year.value_counts().sort_index().to_dict()
    rep["dates"] = {
        "plant_min": str(std.plant_date.min().date()), "plant_max": str(std.plant_date.max().date()),
        "harvest_min": str(std.harvest_date.min().date()), "harvest_max": str(std.harvest_date.max().date()),
        "n_dates_invalid": int((~std.dates_valid).sum()),
        "n_harvest_before_plant": int((std.cycle_days < 0).sum()),
    }
    rep["provinces"] = std.province.value_counts().to_dict()

    pd.crosstab(std.crop_name, std.crop_year, margins=True).to_csv(out_dir / "class_distribution.csv")
    tc = pd.concat({
        "planting": std.plant_date.dt.strftime("%Y-%m").value_counts(),
        "harvest": std.harvest_date.dt.strftime("%Y-%m").value_counts(),
    }, axis=1).fillna(0).astype(int).sort_index()
    tc.to_csv(out_dir / "temporal_coverage.csv")
    pd.crosstab(std.plant_date.dt.strftime("%Y-%m"), std.crop_name).to_csv(out_dir / "planting_month_by_crop.csv")
    std.groupby("crop_name").cycle_days.describe().round(1).to_csv(out_dir / "cycle_days_by_crop.csv")

    rep["area_m2"] = iv.area_distribution(std.area_m2.to_numpy())
    area_cls = std.groupby("crop_name").area_m2.describe(percentiles=[.05, .25, .5, .75, .95]).round(1)
    area_cls.to_csv(out_dir / "area_distribution.csv")
    declared = pd.to_numeric(std["orig_" + f["area_rai"]], errors="coerce") * 1600.0
    ratio = (std.area_m2 / declared).replace([np.inf, -np.inf], np.nan)
    rep["geometry_vs_declared_area_ratio"] = ratio.describe(percentiles=[.05, .5, .95]).round(3).to_dict()

    rep["n_repaired_after_reprojection"] = int(std.geometry_repaired_after_reprojection.sum())
    iv.write_json(rep, out_dir / "inspection.json")   # partial report before the expensive step
    if run_overlaps:
        t0 = time.time()
        orep, pairs = iv.overlap_analysis(std, "crop_year", "crop_name", "plant_date", "harvest_date")
        rep["overlaps"] = orep
        if len(pairs):
            pairs["i_source_id"] = std.source_id.values[pairs.i]
            pairs["j_source_id"] = std.source_id.values[pairs.j]
            pairs["i_crop"] = std.crop_name.values[pairs.i]
            pairs["j_crop"] = std.crop_name.values[pairs.j]
            pairs["i_year"] = std.crop_year.values[pairs.i]
            pairs["j_year"] = std.crop_year.values[pairs.j]
            pairs.sample(min(20000, len(pairs)), random_state=0).to_csv(out_dir / "overlap_pairs_sample.csv", index=False)
            sw = pairs[pairs.same_group]
            (pd.crosstab(std.crop_name.values[sw.i], std.crop_name.values[sw.j])
             .to_csv(out_dir / "overlap_within_year_class_pairs.csv"))
        log.info(f"overlaps: {orep['n_pairs']:,} pairs ({time.time() - t0:.0f}s)")

    plot_reference_polygons(std, out_dir / "reference_polygons_map", class_col="crop_name")
    iv.write_json(rep, out_dir / "inspection.json")
    log.info(f"report -> {out_dir}")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", default=None)
    ap.add_argument("--no-overlaps", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config()
    log = get_logger("01_inspect_inputs")
    in_dir = resolve(args.input_dir or Path(cfg["data_sources"]["agricultural_vectors"]["path"]).parent)
    files = iv.find_vector_files(in_dir)
    log.info(f"vector files found: {[p.name for p in files]}")
    for p in files:
        inspect_file(p, cfg, log, run_overlaps=not args.no_overlaps)


if __name__ == "__main__":
    main()
