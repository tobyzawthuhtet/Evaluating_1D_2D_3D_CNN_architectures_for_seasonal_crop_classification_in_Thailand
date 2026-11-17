"""Inspection of agricultural reference vector files.

Reports feature counts, geometry validity, CRS/extent, attribute schema,
candidate semantic fields (inferred, not assumed), class/temporal coverage,
duplicates, nulls, geometry-area distribution and polygon overlaps.
Inputs are never modified; repaired geometries only live in memory/outputs.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely

from ..common.geom import union_geoms

VECTOR_EXTENSIONS = {".shp", ".gpkg", ".geojson", ".json", ".parquet", ".geoparquet", ".gdb", ".fgb"}

# name patterns used to propose candidate fields; values are verified afterwards
_FIELD_PATTERNS = {
    "crop_name": r"crop|detail|type|class|plant_?name|lc|landuse|nam",
    "crop_code": r"code|cls|class_id|crop_id",
    "planting_date": r"plant|sow|start",
    "harvest_date": r"harv|produce|prod|end",
    "survey_date": r"survey|obs|record|date",
    "year": r"year|yr|season",
    "source_id": r"^id$|_id$|fid|act|uid|objectid|key",
    "area": r"area|rai|ha$|size",
    "admin": r"prov|p_name|amphoe|a_name|tambon|t_name|district|region|zone",
}


def find_vector_files(root: str | Path) -> list[Path]:
    root = Path(root)
    out = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() in VECTOR_EXTENSIONS and not p.name.startswith("."):
            if p.suffix.lower() == ".gdb" and p.is_dir():
                out.append(p)
            elif p.is_file():
                out.append(p)
    return out


def read_vector(path: str | Path, encoding: str | None = None, layer=None, **kw) -> gpd.GeoDataFrame:
    path = Path(path)
    if path.suffix.lower() in {".parquet", ".geoparquet"}:
        return gpd.read_parquet(path)
    return pyogrio.read_dataframe(path, encoding=encoding, layer=layer, use_arrow=True, **kw)


def _parse_dates(s: pd.Series) -> tuple[pd.Series, str | None]:
    """Try common date encodings; return parsed series and the format used."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s, "native"
    s = s.astype("string")
    for fmt in ("%Y%m%d", "%Y-%m-%d", "%d/%m/%Y", "%Y/%m/%d", "%m/%d/%Y"):
        parsed = pd.to_datetime(s, format=fmt, errors="coerce")
        if parsed.notna().mean() > 0.9:
            return parsed, fmt
    return pd.Series(pd.NaT, index=s.index), None


def _numeric_frac(s: pd.Series) -> float:
    return float(pd.to_numeric(s, errors="coerce").notna().mean())


def infer_candidate_fields(df: pd.DataFrame, sample: int = 20000) -> dict[str, list[dict[str, Any]]]:
    """Propose columns for each semantic role, with value-based evidence."""
    sub = df.drop(columns="geometry", errors="ignore")
    sub = sub.sample(min(sample, len(sub)), random_state=0) if len(sub) > sample else sub
    cand: dict[str, list[dict[str, Any]]] = {k: [] for k in _FIELD_PATTERNS}
    for col in sub.columns:
        s = sub[col]
        nunique = int(s.nunique(dropna=True))
        evid = {"column": col, "nunique": nunique, "null_frac": round(float(s.isna().mean()), 4)}
        parsed, fmt = _parse_dates(s)
        if fmt:
            evid["date_format"] = fmt
            evid["date_range"] = [str(parsed.min().date()), str(parsed.max().date())]
        nfrac = _numeric_frac(s)
        evid["numeric_frac"] = round(nfrac, 3)
        if nfrac > 0.95:
            v = pd.to_numeric(s, errors="coerce")
            evid["numeric_range"] = [float(v.min()), float(v.max())]
        for role, pat in _FIELD_PATTERNS.items():
            name_hit = re.search(pat, col, flags=re.I) is not None
            ok = name_hit
            if role in ("planting_date", "harvest_date", "survey_date"):
                ok = name_hit and fmt is not None
            elif role == "year":
                ok = name_hit and nfrac > 0.95 and evid.get("numeric_range", [0, 0])[0] > 1900
            elif role == "crop_name":
                ok = name_hit and nfrac < 0.5 and 1 < nunique < 500
            elif role == "source_id":
                ok = name_hit and nunique > 0.95 * len(sub)
            elif role == "area":
                ok = name_hit and nfrac > 0.95
            if ok:
                cand[role].append(evid)
    return cand


def geometry_checks(gdf: gpd.GeoDataFrame) -> tuple[dict[str, Any], gpd.GeoSeries]:
    geom = gdf.geometry
    valid = shapely.is_valid(geom.values)
    empty = shapely.is_empty(geom.values)
    missing = geom.isna().values
    reasons = pd.Series(shapely.is_valid_reason(geom.values[~valid & ~missing])).str.replace(r"\[.*", "", regex=True)
    repaired = geom.copy()
    if (~valid).any():
        fixed = shapely.make_valid(geom.values[~valid])
        # keep only polygonal parts (make_valid can yield GeometryCollections with lines)
        fixed = np.array([_polygonal(g) for g in fixed], dtype=object)
        repaired.values[~valid] = fixed
    still_invalid = int((~shapely.is_valid(repaired.values)).sum())
    report = {
        "geometry_types": geom.geom_type.value_counts(dropna=False).to_dict(),
        "n_invalid": int((~valid).sum()),
        "invalid_reasons": reasons.value_counts().to_dict(),
        "n_empty": int(empty.sum()),
        "n_missing": int(missing.sum()),
        "n_still_invalid_after_repair": still_invalid,
        "n_multipart": int((geom.geom_type == "MultiPolygon").sum()),
    }
    return report, repaired


def _polygonal(g):
    if g is None or g.is_empty:
        return g
    if g.geom_type in ("Polygon", "MultiPolygon"):
        return g
    polys = [p for p in getattr(g, "geoms", []) if p.geom_type in ("Polygon", "MultiPolygon")]
    return union_geoms(polys)


def area_distribution(areas_m2: np.ndarray) -> dict[str, float]:
    q = np.percentile(areas_m2, [0, 1, 5, 25, 50, 75, 95, 99, 100])
    return {
        **{f"p{p}": round(float(v), 1) for p, v in zip([0, 1, 5, 25, 50, 75, 95, 99, 100], q)},
        "mean": round(float(areas_m2.mean()), 1),
        "total_km2": round(float(areas_m2.sum() / 1e6), 2),
        "n_below_100m2": int((areas_m2 < 100).sum()),        # < 1 S2 pixel
        "n_below_6400m2": int((areas_m2 < 6400).sum()),      # < one 8x8 patch
    }


def overlap_analysis(
    gdf_utm: gpd.GeoDataFrame,
    group_col: str | None,
    class_col: str,
    start_col: str | None = None,
    end_col: str | None = None,
    min_frac: float = 0.05,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Pairwise polygon overlaps (intersection area >= min_frac of the smaller polygon).

    Pairs are only formed within the same ``group_col`` value (e.g. crop year)
    when given, plus a separate cross-group count. Also reports whether
    overlapping records' growing periods overlap in time (true conflicts) or are
    sequential (multiple cropping cycles on one parcel).
    """
    geoms = gdf_utm.geometry.values
    tree = shapely.STRtree(geoms)
    left, right = tree.query(geoms, predicate="intersects")
    keep = left < right
    left, right = left[keep], right[keep]
    inter = shapely.area(shapely.intersection(geoms[left], geoms[right], grid_size=0.01))
    amin = np.minimum(shapely.area(geoms[left]), shapely.area(geoms[right]))
    frac = np.divide(inter, amin, out=np.zeros_like(inter), where=amin > 0)
    sig = frac >= min_frac
    left, right, frac = left[sig], right[sig], frac[sig]
    pairs = pd.DataFrame({"i": left, "j": right, "overlap_frac_of_smaller": frac})
    cls = gdf_utm[class_col].to_numpy()
    pairs["same_class"] = cls[left] == cls[right]
    if group_col:
        grp = gdf_utm[group_col].to_numpy()
        pairs["same_group"] = grp[left] == grp[right]
    if start_col and end_col:
        s = gdf_utm[start_col].to_numpy()
        e = gdf_utm[end_col].to_numpy()
        pairs["time_overlap"] = (np.maximum(s[left], s[right]) < np.minimum(e[left], e[right]))
    n_poly_involved = int(np.unique(np.concatenate([left, right])).size)
    rep: dict[str, Any] = {
        "min_overlap_frac_of_smaller": min_frac,
        "n_pairs": int(len(pairs)),
        "n_polygons_involved": n_poly_involved,
        "frac_polygons_involved": round(n_poly_involved / max(len(gdf_utm), 1), 4),
        "n_near_duplicate_pairs_frac_ge_0.95": int((pairs.overlap_frac_of_smaller >= 0.95).sum()),
    }
    if group_col:
        g = pairs[pairs.same_group]
        rep["within_group"] = {"n_pairs": int(len(g)), "n_diff_class": int((~g.same_class).sum())}
        if "time_overlap" in pairs:
            rep["within_group"]["n_time_overlapping"] = int(g.time_overlap.sum())
            rep["within_group"]["n_time_overlapping_diff_class"] = int((g.time_overlap & ~g.same_class).sum())
        rep["cross_group_pairs"] = int((~pairs.same_group).sum())
    if "time_overlap" in pairs:
        rep["n_time_overlapping_pairs"] = int(pairs.time_overlap.sum())
        rep["n_time_overlapping_diff_class"] = int((pairs.time_overlap & ~pairs.same_class).sum())
    return rep, pairs


def basic_profile(df: pd.DataFrame) -> dict[str, Any]:
    attrs = df.drop(columns="geometry", errors="ignore")
    dup_attr = int(attrs.duplicated().sum())
    wkb = shapely.to_wkb(df.geometry.values) if "geometry" in df else None
    dup_geom = int(pd.Series(wkb).duplicated().sum()) if wkb is not None else None
    return {
        "n_features": int(len(df)),
        "columns": {c: str(t) for c, t in attrs.dtypes.items()},
        "nulls": {c: int(v) for c, v in attrs.isna().sum().items() if v},
        "n_duplicate_attribute_rows": dup_attr,
        "n_duplicate_geometries": dup_geom,
    }


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return str(obj)
    return obj


def write_json(obj, path: str | Path) -> None:
    Path(path).write_text(json.dumps(to_jsonable(obj), indent=2, default=str))
