"""Scene catalogues for the local NAS Sentinel archives.

Nothing is downloaded: both archives are already on the NAS, so "acquisition"
means indexing the scenes that intersect the grid during the study period and
assigning each one to its season instance and weekly bin.

* Sentinel-2 L2A: SAFE products under ``<root>/<zone>/<band>/<square>/``. The
  same datatake is sometimes delivered twice (re-processing); the product with
  the highest baseline / latest processing time is kept.
* Sentinel-1 FastSAR GeoTIFFs: one file per slice, EPSG:4326. The NAS catalogue
  API is down (HTTP 500), so footprints come from the GeoTIFF headers. File
  names are duplicated across the fs7 and fs6 roots; the first root wins.
"""
from __future__ import annotations

import glob
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform_bounds

from ..common.grid import Grid
from ..common.seasons import SeasonInstance

S2_TILE_SIZE_M = 109800.0


def _bins(instances: list[SeasonInstance]) -> list[tuple[str, int, pd.Timestamp, pd.Timestamp]]:
    out = []
    for si in instances:
        edges = list(si.weekly_bins()) + [si.end]
        for w, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            out.append((si.id, w, a, min(b, si.end)))
    return out


def assign_weeks(times: pd.Series, instances: list[SeasonInstance]) -> pd.DataFrame:
    """(instance, week, week_start) for each timestamp; NaN outside all seasons.

    Bins are assigned on the UTC calendar date, so a scene belongs to exactly
    one week of exactly one season instance (seasons are half-open).
    """
    day = pd.to_datetime(times, utc=True).dt.floor("D")
    inst = pd.Series(pd.NA, index=times.index, dtype="object")
    week = pd.Series(-1, index=times.index, dtype=int)
    wstart = pd.Series(pd.NaT, index=times.index, dtype="datetime64[ns, UTC]")
    for iid, w, a, b in _bins(instances):
        m = (day >= a) & (day < b)
        inst[m], week[m], wstart[m] = iid, w, a
    return pd.DataFrame({"instance": inst, "week": week, "week_start": wstart})


# --------------------------------------------------------------------------- S2
def _s2_tile_bounds(tile: str, safe_dir: str) -> tuple[float, float, float, float]:
    p = glob.glob(f"{safe_dir}/GRANULE/*/IMG_DATA/R20m/*_SCL_20m.jp2")
    with rasterio.open(p[0]) as s:
        return tuple(s.bounds)


def index_s2(roots: list[str], grid: Grid, start: pd.Timestamp, end: pd.Timestamp,
             tiles: list[str] | None = None) -> pd.DataFrame:
    """One row per (tile, datatake) inside [start, end) intersecting ``grid``."""
    zone = grid.crs.split(":")[1][-2:]   # EPSG:32647 -> "47"
    rows = []
    for root in roots:
        for band_dir in sorted(glob.glob(f"{root}/{zone}/*")):
            for sq_dir in sorted(glob.glob(f"{band_dir}/*")):
                tile = f"{zone}{Path(band_dir).name}{Path(sq_dir).name}"
                if tiles and tile not in tiles:
                    continue
                for safe in glob.glob(f"{sq_dir}/*.SAFE"):
                    p = Path(safe).name.split("_")
                    if len(p) < 7 or p[1] != "MSIL2A":
                        continue
                    t = pd.Timestamp(p[2], tz="UTC")
                    if not (start <= t < end):
                        continue
                    rows.append({"tile": tile, "platform": p[0], "sensing_time": t,
                                 "baseline": int(p[3][1:]), "rel_orbit": p[4],
                                 "processing_time": pd.Timestamp(p[6].replace(".SAFE", ""), tz="UTC"),
                                 "path": safe, "root": root})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values(["tile", "sensing_time", "baseline", "processing_time"])
    n0 = len(df)
    df = df.drop_duplicates(["tile", "sensing_time"], keep="last").reset_index(drop=True)
    df.attrs["n_reprocessed_dropped"] = n0 - len(df)
    # tile footprints (one header read per tile) -> keep tiles that touch the grid
    gx0, gy0, gx1, gy1 = grid.bounds
    fp = {}
    for tile, g in df.groupby("tile"):
        fp[tile] = _s2_tile_bounds(tile, g["path"].iloc[0])
    df[["tx0", "ty0", "tx1", "ty1"]] = np.array([fp[t] for t in df["tile"]])
    hit = (df.tx0 < gx1) & (df.tx1 > gx0) & (df.ty0 < gy1) & (df.ty1 > gy0)
    return df[hit].reset_index(drop=True)


# --------------------------------------------------------------------------- S1
def _s1_header(path: str) -> dict:
    try:
        with rasterio.open(path) as s:
            return {"path": path, "w": s.bounds.left, "s": s.bounds.bottom, "e": s.bounds.right,
                    "n": s.bounds.top, "crs": str(s.crs), "count": s.count, "width": s.width,
                    "height": s.height, "dtype": s.dtypes[0], "ok": True}
    except Exception as e:  # unreadable / truncated file on the NAS
        return {"path": path, "ok": False, "error": str(e)[:200]}


def index_s1(roots: dict, alt_roots: list[str], grid: Grid, start: pd.Timestamp, end: pd.Timestamp,
             asc_hours=(9, 14), desc_hours=(21, 2), workers: int = 16) -> pd.DataFrame:
    """One row per FastSAR slice inside [start, end) intersecting ``grid``.

    Orbit pass is inferred from the UTC acquisition hour (Thailand, UTC+7):
    ascending ~11 UTC (18 h local), descending ~23 UTC (06 h local).
    """
    years = range(start.year, end.year + 1)
    files: dict[str, str] = {}
    dup = 0
    for y in years:
        dirs = [roots[y]] if y in roots else []
        dirs += [a.format(year=y) for a in alt_roots]
        for d in dirs:
            for f in sorted(glob.glob(f"{d}/S1*_*.tif")):
                name = os.path.basename(f)
                if name in files:
                    dup += 1
                    continue
                files[name] = f
    rows = []
    for name, f in files.items():
        stem = name[:-4]
        try:
            plat, ts = stem.split("_")[:2]
            t = pd.Timestamp(ts, tz="UTC")
        except ValueError:
            continue
        if start <= t < end:
            rows.append({"name": name, "platform": plat, "sensing_time": t, "path": f})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    with ThreadPoolExecutor(workers) as ex:
        hdr = pd.DataFrame(list(ex.map(_s1_header, df["path"])))
    df = df.merge(hdr, on="path", how="left")
    gb = transform_bounds(grid.rio_crs, "EPSG:4326", *grid.bounds)
    ok = df["ok"].fillna(False).astype(bool)
    hit = ok & (df.w < gb[2]) & (df.e > gb[0]) & (df.s < gb[3]) & (df.n > gb[1])
    hour = df["sensing_time"].dt.hour
    df["pass"] = np.where((hour >= asc_hours[0]) & (hour <= asc_hours[1]), "ASC",
                          np.where((hour >= desc_hours[0]) | (hour <= desc_hours[1]), "DESC", "UNK"))
    df.attrs["n_duplicate_names"] = dup
    df.attrs["n_unreadable"] = int((~ok).sum())
    return df[hit].reset_index(drop=True)
