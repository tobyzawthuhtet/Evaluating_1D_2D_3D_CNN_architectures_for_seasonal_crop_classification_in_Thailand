"""Fuse season-specific vector crop labels with ESRI non-crop land cover.

Priority rules (per pixel, per season instance):
  1. Vector crop label from parcels whose crop is in the field during the
     season (harmonize_classes.season_eligibility). Overlapping eligible
     parcels with different classes -> excluded (conflict). Vector crop on
     ESRI Water / Built -> conflict, excluded by default. ESRI never
     overwrites a vector crop label.
  2. ESRI Water / Trees / Built Area (and ESRI Crops -> Unknown Crops when
     enabled) ONLY outside every reference parcel footprint (all survey years)
     plus a buffer, and only on pixels whose ESRI class is spatially
     homogeneous (eroded class regions).
  3. Everything else -> 0 (unlabelled) or 255 (excluded, reason in conflict_flag).

Outputs per season instance (data/interim/harmonized_labels/<id>/):
  labels.tif            label_class (uint8; 0 nodata, 255 excluded)
  vector_class.tif      vector-only class raster (pre-merge; 255 = multi-class overlap)
  label_source.tif      0 none / 1 vector / 2 esri / 3 excluded
  label_confidence.tif  0-100
  conflict_flag.tif     bitmask (labels.yaml conflict_bits)
  vector_id.tif         uid of the winning parcel (int32, 0 = none)
  planting_date.tif     planting date of that parcel, days since 1970-01-01 (int32, -1 = none)
  esri_class.tif        original ESRI class of the reference ESRI year (uint8)
  provenance.json, record_stats.parquet, class_distribution.csv
"""
from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.windows import Window
from tqdm import tqdm

from ..common.grid import Grid, crop, verify_readable
from ..common.seasons import SeasonInstance
from . import rasterize_labels as rz
from .harmonize_classes import class_tables, season_eligibility

LAYERS = {  # name: (dtype, nodata)
    "labels": ("uint8", None),
    "vector_class": ("uint8", None),
    "label_source": ("uint8", None),
    "label_confidence": ("uint8", None),
    "conflict_flag": ("uint8", None),
    "vector_id": ("int32", 0),
    "planting_date": ("int32", -1),
    "esri_class": ("uint8", 0),
}

_EPOCH = np.datetime64("1970-01-01", "D")


def esri_year_for(si: SeasonInstance, available_years) -> tuple[int, bool]:
    """ESRI year containing the season mid-point; nearest available otherwise (mismatch=True)."""
    y = si.midpoint.year
    if y in available_years:
        return y, False
    nearest = min(available_years, key=lambda a: abs(a - y))
    return nearest, True


# --------------------------------------------------------------------------
# worker state (inherited by forked workers; avoids pickling 1M polygons)
# --------------------------------------------------------------------------
_S: dict = {}


def _init_state(**kw):
    _S.clear()
    _S.update(kw)


def _process_window(args):
    core, padded = args
    S = _S
    grid: Grid = S["grid"]
    lab = S["lab"]
    bits = lab["conflict_bits"]
    conf = lab["confidence"]
    srcc = lab["source_codes"]
    mrg = lab["merge"]
    EX = lab["exclude_code"]
    shape = (int(padded.height), int(padded.width))
    tr = grid.window_transform(padded)
    wb = grid.window_bounds(padded)

    # ---- vector layers -----------------------------------------------------
    idx = rz.query_window(S["tree"], wb)
    elig = S["eligible"][idx]
    e_idx = idx[elig]
    geoms = S["geoms"]
    # footprint of all reference parcels (any year / crop) -> ESRI exclusion
    footprint = rz.rasterize_mask(geoms[idx], shape, tr, all_touched=True)
    # parcels of this crop year that are not in the field this season
    same_year = idx[S["same_year"][idx] & ~elig]
    in_year_parcel = rz.rasterize_mask(geoms[same_year], shape, tr)

    codes = S["codes"][e_idx]                       # -1 for crop types mapped to null
    mapped = codes > 0
    presence = rz.rasterize_class_presence(geoms[e_idx[mapped]], codes[mapped], S["class_codes"], shape, tr)
    n_cls = presence.sum(0)
    dropped = rz.rasterize_mask(geoms[e_idx[~mapped]], shape, tr)
    # winning parcel: largest season overlap burnt last
    order = np.argsort(S["overlap"][e_idx], kind="stable")
    vid = rz.rasterize_values(geoms[e_idx[order]], S["uid"][e_idx[order]], shape, tr, dtype="int32")
    vclass = np.zeros(shape, np.uint8)
    one = n_cls == 1
    vclass[one] = np.asarray(S["class_codes"], np.uint8)[presence[:, one].argmax(0)]
    vclass[n_cls > 1] = EX
    boundary = rz.edge_pixels(vid, mrg["vector_boundary_erosion_px"])

    # ---- ESRI -------------------------------------------------------------
    with rasterio.open(S["esri_path"]) as src:
        # by bounds, so sub-grids (test windows) align with the full-grid ESRI raster
        ewin = rasterio.windows.from_bounds(*wb, transform=src.transform).round_offsets().round_lengths()
        esri = src.read(1, window=ewin, boundless=True, fill_value=0)
        if esri.shape != shape:
            raise ValueError(f"ESRI window {esri.shape} != grid window {shape} (grid misalignment)")
    esri_hom = rz.homogeneous(esri, mrg["esri_erosion_px"])
    esri_target = S["esri_lut"][esri]
    excl_zone = rz.dilate(footprint, mrg["esri_exclusion_buffer_px"])

    # ---- compose ----------------------------------------------------------
    label = np.zeros(shape, np.uint8)
    source = np.zeros(shape, np.uint8)
    confid = np.zeros(shape, np.uint8)
    flag = np.zeros(shape, np.uint8)

    vec = n_cls >= 1
    flag[n_cls > 1] |= bits["multi_record_class_conflict"]
    flag[boundary & vec] |= bits["vector_boundary"]
    hard = vec & np.isin(esri, mrg["vector_esri_conflict_classes"])
    flag[hard] |= bits["vector_vs_esri"]

    label[one] = vclass[one]
    source[one] = srcc["vector"]
    confid[one] = conf["vector_interior"]
    soft = one & ~np.isin(esri, [4, 5]) & ~hard          # ESRI not Crops / Flooded veg
    confid[soft] = conf["vector_interior_esri_disagree"]
    bnd = one & boundary
    confid[bnd] = np.minimum(confid[bnd], conf["vector_boundary"])
    if mrg["exclude_vector_boundary"]:
        label[bnd], source[bnd], confid[bnd] = EX, srcc["excluded"], 0
    if mrg["exclude_vector_esri_conflicts"]:
        label[hard], source[hard], confid[hard] = EX, srcc["excluded"], 0
    multi = n_cls > 1
    label[multi], source[multi], confid[multi] = EX, srcc["excluded"], 0

    drop_only = dropped & ~vec
    flag[drop_only] |= bits["dropped_crop_type"]
    label[drop_only], source[drop_only] = EX, srcc["excluded"]

    off_season = in_year_parcel & ~vec & ~dropped
    flag[off_season] |= bits["parcel_not_in_season"]
    label[off_season], source[off_season] = EX, srcc["excluded"]

    esri_ok = (~excl_zone) & esri_hom & (esri_target > 0)
    label[esri_ok] = esri_target[esri_ok]
    source[esri_ok] = srcc["esri"]
    confid[esri_ok] = conf["esri_interior"]
    unk = esri_ok & (esri_target == 12)
    confid[unk] = conf["esri_unknown_crops"]
    if S["esri_mismatch"]:
        flag[esri_ok] |= bits["esri_year_mismatch"]

    if S.get("aoi") is not None:   # nothing is labelled outside the working AOI
        outside = ~rz.rasterize_mask([S["aoi"]], shape, tr, all_touched=False)
        label[outside], source[outside], confid[outside], flag[outside] = 0, 0, 0, 0

    pdate = np.full(shape, -1, np.int32)
    has = vid > 0
    pdate[has] = S["plant_days"][vid[has]]   # indexed by uid

    out = {"labels": label, "vector_class": vclass, "label_source": source, "label_confidence": confid,
           "conflict_flag": flag, "vector_id": vid, "planting_date": pdate, "esri_class": esri}
    out = {k: crop(v, core, padded) for k, v in out.items()}

    # ---- per-record pixel statistics (core only) ---------------------------
    v = out["vector_id"]
    m = v > 0
    stats = {}
    for name, cond in {
        "px_total": m,
        "px_labelled": m & (out["label_source"] == srcc["vector"]),
        "px_boundary": m & (out["conflict_flag"] & bits["vector_boundary"] > 0),
        "px_multi_class_conflict": m & (out["conflict_flag"] & bits["multi_record_class_conflict"] > 0),
        "px_esri_water": m & (out["esri_class"] == 1),
        "px_esri_built": m & (out["esri_class"] == 7),
        "px_esri_trees": m & (out["esri_class"] == 2),
    }.items():
        u, c = np.unique(v[cond], return_counts=True)
        stats[name] = (u, c)
    return core, out, stats


def merge_season(si: SeasonInstance, vectors, grid: Grid, esri_path: Path, esri_year: int, esri_mismatch: bool,
                 lab: dict, out_dir: Path, tile: int, n_workers: int, log=None, aoi_geom=None) -> dict:
    out_dir = Path(out_dir)
    done = out_dir / "provenance.json"
    if done.exists():
        if log:
            log.info(f"{si.id}: already merged -> {out_dir}")
        return json.loads(done.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    classes = class_tables(lab)
    eligible, overlap = season_eligibility(vectors, si, lab)
    codes = vectors["class_code"].fillna(-1).to_numpy(dtype=np.int16)
    if not lab.get("include_unknown_crops", True):
        codes = np.where(codes == 12, -1, codes)
    plant = vectors["plant_date"].to_numpy().astype("datetime64[D]")
    uids = vectors["uid"].to_numpy(np.int64)
    plant_days = np.full(int(uids.max()) + 1, -1, np.int32)        # lookup by uid
    plant_days[uids] = np.where(np.isnat(plant), -1, (plant - _EPOCH).astype(np.int64))

    lut = np.zeros(256, np.uint8)
    for k, v in lab["esri_class_map"].items():
        if v is not None and (v != 12 or lab.get("include_unknown_crops", True)):
            lut[int(k)] = v

    # parcels surveyed in a crop year spanned by the season but whose crop is not
    # in the field this season (fallow / between cycles) -> excluded, never background
    same_year = vectors["crop_year"].isin({si.start.year, si.end.year}).fillna(False).to_numpy(bool) & ~eligible

    geoms = vectors.geometry.values
    _init_state(grid=grid, lab=lab, tree=shapely.STRtree(geoms), geoms=geoms, eligible=eligible, overlap=overlap,
                codes=codes, uid=vectors["uid"].to_numpy(np.int32), class_codes=classes.code.tolist(),
                same_year=same_year, esri_path=str(esri_path), esri_lut=lut, esri_mismatch=esri_mismatch,
                plant_days=plant_days, aoi=aoi_geom)

    halo = max(lab["merge"]["vector_boundary_erosion_px"], lab["merge"]["esri_erosion_px"],
               lab["merge"]["esri_exclusion_buffer_px"]) + 1
    wins = list(grid.windows(tile, halo))
    dsts = {}
    for name, (dt, nd) in LAYERS.items():
        dsts[name] = rasterio.open(out_dir / f"{name}.part.tif", "w", **grid.profile(dt, nodata=nd))
    n = int(uids.max()) + 1
    rec = {k: np.zeros(n, np.int64) for k in ["px_total", "px_labelled", "px_boundary", "px_multi_class_conflict",
                                               "px_esri_water", "px_esri_built", "px_esri_trees"]}
    hist = np.zeros((4, 256), np.int64)   # source x label
    flag_hist = np.zeros(256, np.int64)
    ctx = mp.get_context("fork")
    with ctx.Pool(n_workers) as pool:
        for core, out, stats in tqdm(pool.imap_unordered(_process_window, wins), total=len(wins), desc=si.id):
            for name, arr in out.items():
                dsts[name].write(arr, 1, window=core)
            for k, (u, c) in stats.items():
                np.add.at(rec[k], u, c)
            np.add.at(hist, (out["label_source"].ravel(), out["labels"].ravel()), 1)
            flag_hist += np.bincount(out["conflict_flag"].ravel(), minlength=256)
    for name, d in dsts.items():
        d.update_tags(season_instance=si.id, reference_year=str(si.year), esri_year=str(esri_year),
                      season_start=str(si.start.date()), season_end_exclusive=str(si.end.date()))
        d.close()
        nbad = verify_readable(out_dir / f"{name}.part.tif")
        if nbad:
            raise IOError(f"{si.id}/{name}: {nbad} unreadable blocks after write - rerun this instance")
        (out_dir / f"{name}.part.tif").rename(out_dir / f"{name}.tif")

    # ---- tables -------------------------------------------------------------
    rs = pd.DataFrame({k: v[uids] for k, v in rec.items()})
    rs.insert(0, "uid", uids)
    rs["source_id"] = vectors["source_id"].to_numpy()
    rs["crop_name"] = vectors["crop_name"].to_numpy()
    rs["class_code"] = codes
    rs["eligible"] = eligible
    rs["season_overlap_days"] = overlap
    rs = rs[rs.eligible | (rs.px_total > 0)]
    rs.to_parquet(out_dir / "record_stats.parquet", index=False)

    names = dict(zip(classes.code, classes.name))
    names[lab["exclude_code"]] = "Excluded"
    names[0] = "Unlabelled"
    src_names = {v: k for k, v in lab["source_codes"].items()}
    rows = [{"source": src_names.get(s, s), "label_code": c, "label_name": names.get(c, str(c)),
             "pixels": int(hist[s, c]), "area_km2": round(hist[s, c] * grid.res ** 2 / 1e6, 3)}
            for s in range(4) for c in range(256) if hist[s, c]]
    cd = pd.DataFrame(rows)
    cd.to_csv(out_dir / "class_distribution.csv", index=False)
    parcels = rs[rs.px_labelled > 0].groupby("class_code").agg(n_parcels=("uid", "size"), px=("px_labelled", "sum"))
    parcels.to_csv(out_dir / "parcels_per_class.csv")

    flags = {name: int(flag_hist[[f for f in range(256) if f & bit]].sum()) for name, bit in lab["conflict_bits"].items()}
    prov = {
        "season_instance": si.id, "season_start": str(si.start.date()), "season_end_exclusive": str(si.end.date()),
        "reference_year": si.year, "esri_year": esri_year, "esri_year_mismatch": esri_mismatch,
        "esri_path": str(esri_path), "n_records_eligible": int(eligible.sum()),
        "eligible_by_crop": vectors.loc[eligible, "crop_name"].value_counts().to_dict(),
        "flag_pixel_counts": flags, "label_rules": {k: lab[k] for k in ["merge", "confidence", "season_eligibility",
                                                                      "esri_class_map", "vector_class_map",
                                                                      "include_unknown_crops"]},
        "layers": {k: str(out_dir / f"{k}.tif") for k in LAYERS},
        "grid": {"crs": grid.crs, "res": grid.res, "bounds": grid.bounds},
        "seconds": round(time.time() - t0, 1),
    }
    done.write_text(json.dumps(prov, indent=2, default=str))
    return prov
