"""Standardise reference vectors and map crop names to the target class schema.

Produces one tidy GeoDataFrame (EPSG of the analysis grid) with:
  uid             int32 >= 1, used as the value in vector-ID rasters
  source_id       original unique record ID (e.g. OAE `act`)
  crop_name       original crop name
  class_code      target class code (nullable: crop types mapped to null are kept but flagged)
  crop_year       crop year in CE (Buddhist Era converted)
  plant_date, harvest_date  tz-aware UTC timestamps
  cycle_days, dates_valid, area_m2, province
plus every original attribute prefixed with ``orig_``.
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from .inspect_vectors import _polygonal
from ..common.seasons import SeasonInstance, overlap_days


def class_tables(labels_cfg: dict) -> pd.DataFrame:
    classes = pd.DataFrame(labels_cfg["classes"])
    if not labels_cfg.get("include_unknown_crops", True):
        classes = classes[classes.name != "Unknown Crops"].copy()
        classes["index"] = np.arange(len(classes))
    return classes.reset_index(drop=True)


def standardise_vectors(gdf: gpd.GeoDataFrame, labels_cfg: dict, target_crs: str) -> gpd.GeoDataFrame:
    f = labels_cfg["vector_fields"]
    fmt = f["date_format"]
    out = gpd.GeoDataFrame(
        {"orig_" + c: gdf[c].values for c in gdf.columns if c != "geometry"},
        geometry=gdf.geometry.values,
        crs=gdf.crs,
    )
    out.insert(0, "uid", np.arange(1, len(gdf) + 1, dtype=np.int32))
    out["source_id"] = gdf[f["source_id"]].astype(str).values
    out["crop_name"] = gdf[f["crop_name"]].astype(str).str.strip().values
    year_raw = pd.to_numeric(gdf[f["crop_year_be"]], errors="coerce")
    off = f.get("buddhist_era_offset", 0)
    # convert only values that are clearly Buddhist Era (> 2400)
    out["crop_year"] = pd.Series(np.where(year_raw > 2400, year_raw - off, year_raw), index=gdf.index).astype("Int32").values
    out["plant_date"] = pd.to_datetime(gdf[f["planting_date"]], format=fmt, errors="coerce", utc=True).values
    out["harvest_date"] = pd.to_datetime(gdf[f["harvest_date"]], format=fmt, errors="coerce", utc=True).values
    out["cycle_days"] = (out["harvest_date"] - out["plant_date"]).dt.days.astype("Int32")
    elig = labels_cfg["season_eligibility"]
    out["dates_valid"] = (
        out.plant_date.notna() & out.harvest_date.notna()
        & (out.cycle_days >= elig["min_cycle_days"]) & (out.cycle_days <= elig["max_cycle_days"])
    ).fillna(False).astype(bool)
    out["province"] = gdf[f["province"]].astype(str).values if f.get("province") else None

    cmap = labels_cfg["vector_class_map"]
    unmapped = sorted(set(out.crop_name) - set(cmap))
    if unmapped:
        raise ValueError(f"Crop names without an entry in labels.vector_class_map: {unmapped}")
    codes = out.crop_name.map(cmap)
    if not labels_cfg.get("include_unknown_crops", True):
        codes = codes.where(codes != 12)
    out["class_code"] = codes.astype("Int16")

    out = out.to_crs(target_crs)
    # reprojection can re-introduce self-intersections; repair again in the target CRS
    bad = ~shapely.is_valid(out.geometry.values)
    if bad.any():
        out.loc[bad, "geometry"] = [_polygonal(g) for g in shapely.make_valid(out.geometry.values[bad])]
    out["geometry_repaired_after_reprojection"] = bad
    out["area_m2"] = out.geometry.area.astype(np.float64)
    return out


def season_eligibility(gdf: pd.DataFrame, si: SeasonInstance, labels_cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Which records are valid labels for season instance ``si``.

    The crop must be in the field for a substantial part of the season:
    overlap([plant, harvest), season) >= frac * min(season_len, cycle_len).
    Returns (eligible_mask, overlap_days).
    """
    frac = labels_cfg["season_eligibility"]["min_overlap_frac"]
    ov = overlap_days(gdf["plant_date"], gdf["harvest_date"], si.start, si.end)
    cyc = gdf["cycle_days"].fillna(0).to_numpy(dtype=float)
    need = frac * np.minimum(si.length_days, cyc)
    ok = gdf["dates_valid"].to_numpy() & (ov > 0) & (ov >= need)
    return ok, ov


def eligibility_table(gdf: pd.DataFrame, instances: list[SeasonInstance], labels_cfg: dict) -> pd.DataFrame:
    rows = []
    for si in instances:
        ok, _ = season_eligibility(gdf, si, labels_cfg)
        sub = gdf.loc[ok]
        for name, n in sub.crop_name.value_counts().items():
            rows.append({"season_instance": si.id, "crop_name": name, "n_records": int(n),
                         "class_code": cmap_get(labels_cfg, name),
                         "area_km2": round(float(sub.loc[sub.crop_name == name, "area_m2"].sum() / 1e6), 3)})
    return pd.DataFrame(rows)


def cmap_get(labels_cfg: dict, name: str):
    return labels_cfg["vector_class_map"].get(name)


def class_mapping_table(gdf: pd.DataFrame, labels_cfg: dict) -> pd.DataFrame:
    classes = class_tables(labels_cfg).set_index("code")
    t = (gdf.groupby("crop_name", dropna=False)
         .agg(n_records=("uid", "size"), area_km2=("area_m2", lambda a: a.sum() / 1e6))
         .reset_index())
    t["source"] = "vector:detail_nam"
    t["target_code"] = t.crop_name.map(labels_cfg["vector_class_map"])
    t["target_class"] = t.target_code.map(lambda c: classes.name.get(c) if pd.notna(c) else "EXCLUDED")
    esri = pd.DataFrame([
        {"crop_name": f"ESRI {k}", "source": "esri:io-lulc-annual-v02", "target_code": v,
         "target_class": classes.name.get(v) if v is not None else "NOT USED"}
        for k, v in labels_cfg["esri_class_map"].items()
    ])
    return pd.concat([t, esri], ignore_index=True)
