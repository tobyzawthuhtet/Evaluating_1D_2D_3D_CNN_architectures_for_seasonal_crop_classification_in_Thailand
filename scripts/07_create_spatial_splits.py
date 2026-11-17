#!/usr/bin/env python
"""Stage 07 - geographic train / validation / test partitions (before any sampling).

Outputs (data/processed/spatial_splits/):
  partition.tif               block partition after AOI mask + buffer (shared by all seasons)
  <instance>/split.tif        partition after object-level exclusion for that season instance
  blocks.gpkg / blocks_wgs84.geojson   block polygons with partition, province, label counts
  aoi_wgs84.geojson
  split_stats.csv             pixels / parcels / valid 8x8 patch anchors per instance x class x partition
  split_audit.json            leakage audit (footprints, parcel IDs, parcel geometries)
  spatial_dependence.csv      P(same class) vs distance (block / buffer justification)
Figures -> outputs/reports/splits/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import features
from shapely.geometry import box

from src.common.aoi import get_aoi_and_grid
from src.common.config import ensure_dir, load_config, resolve
from src.common.geom import union_geoms
from src.common.grid import verify_readable
from src.common.logging_utils import get_logger
from src.common.progress import Progress
from src.labels.harmonize_classes import class_tables
from src.sampling import spatial_split as sp
from src.visualization.split_plots import plot_dependence, plot_split_map, plot_split_shares

LABEL_ROOT = "data/interim/harmonized_labels"
OUT = "data/processed/spatial_splits"


def write_raster(arr, path, grid, dtype="uint8", nodata=None):
    part = Path(str(path).replace(".tif", ".part.tif"))
    with rasterio.open(part, "w", **grid.profile(dtype, nodata=nodata)) as d:
        d.write(arr.astype(dtype), 1)
    if verify_readable(part):
        raise IOError(f"corrupt write: {part}")
    part.rename(path)


def read_full(path):
    with rasterio.open(path) as s:
        return s.read(1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="recompute even if outputs exist")
    args = ap.parse_args(argv)
    cfg = load_config()
    log = get_logger("07_spatial_splits")
    sc = cfg["experiments"]["spatial_split"]
    patch = cfg["experiments"]["sampling"]["patch_size"]
    lab = cfg["labels"]
    out = ensure_dir(OUT)
    rep = ensure_dir(Path(cfg["project"]["paths"]["reports"]) / "splits")
    if (out / "split_audit.json").exists() and not args.force:
        log.info("splits exist (use --force to recompute)")
        return

    aoi, grid = get_aoi_and_grid(cfg)
    instances = cfg["experiments"]["study"]["season_instances"]
    classes = class_tables(lab)
    codes = classes.code.tolist()
    names = dict(zip(classes.code, classes.name))
    block_px = int(round(sc["block_size_m"] / grid.res))
    half = int(np.ceil(sc["buffer_px"] / 2))
    prog = Progress("spatial_splits", total=len(instances) * 2 + 4)
    t0 = time.time()

    aoi_geom = union_geoms(list(aoi.to_crs(grid.crs).geometry.values))
    aoi_mask = features.rasterize([(aoi_geom, 1)], out_shape=(grid.height, grid.width), transform=grid.transform,
                                  fill=0, dtype="uint8").astype(bool)
    prog.step("aoi mask")

    # ---- 1. spatial dependence diagnostic ---------------------------------
    lags = [1, 2, 4, 8, 16, 32, 64, 100, 150, 250, 400, 600, 1000, 1500]
    dep = []
    for sid in instances:
        L = read_full(resolve(LABEL_ROOT) / sid / "labels.tif")
        for scope, vc in [("crops_vector", [1, 2, 3, 4]), ("all_classes", codes)]:
            d = sp.same_class_vs_distance(L, vc, lags, 200_000, cfg["project"]["project"]["random_seed"])
            d["instance"], d["scope"] = sid, scope
            dep.append(d)
        del L
    dep = pd.concat(dep, ignore_index=True)
    dep["lag_m"] = dep.lag_px * grid.res
    dep.to_csv(out / "spatial_dependence.csv", index=False)
    g = dep.groupby(["scope", "lag_m"]).p_same.mean().unstack(0)
    base = dep.groupby("scope").baseline_random.mean()
    excess = (g - base) / (g.iloc[0] - base)
    rng_m = {s: float(excess.index[np.argmax(excess[s].values < 0.1)]) if (excess[s] < 0.1).any() else None
             for s in excess.columns}
    log.info(f"label dependence: lag where excess similarity < 10% of lag-0: {rng_m}")
    plot_dependence(dep, rep / "spatial_dependence", sc["block_size_m"], sc["buffer_px"] * grid.res)
    prog.step("spatial dependence")

    # ---- 2. block counts per instance x class ------------------------------
    nbr, nbc = sp.block_shape(grid, block_px)
    counts = np.zeros((nbr, nbc, len(instances), len(codes)), np.int64)
    for i, sid in enumerate(instances):
        counts[:, :, i, :] = sp.block_class_counts(resolve(LABEL_ROOT) / sid / "labels.tif", grid, block_px, codes)
        prog.step(f"block counts {sid}")
    aoi_frac = sp.block_aoi_fraction(aoi_mask, block_px)
    X = counts.reshape(nbr * nbc, -1)
    has = (X.sum(1) > 0) & (aoi_frac.ravel() > 0)
    log.info(f"blocks: {nbr}x{nbc} of {block_px} px; {has.sum()} contain labels inside the AOI")

    # Weights: every (instance, class) column counts equally; columns whose total is
    # tiny are down-weighted so a handful of pixels cannot dominate the search.
    tot = X[has].sum(0).astype(float)
    w = np.where(tot >= 1000, 1.0, 0.1)
    assign, j0, j1 = sp.assign_blocks(X[has], sc["fractions"], sc["n_search_iterations"] * 20, sc["seed"], w, log)
    log.info(f"assignment objective {j0:.5f} -> {j1:.5f}")
    block_assign = np.zeros(nbr * nbc, np.uint8)
    block_assign[has] = assign
    block_assign = block_assign.reshape(nbr, nbc)

    # ---- 3. partition raster ----------------------------------------------
    part = sp.block_partition_raster(block_assign, block_px, grid.height, grid.width)
    part[~aoi_mask] = 0
    part = sp.apply_buffer(part, half)
    write_raster(part, out / "partition.tif", grid)
    prog.step("partition raster")

    # ---- 4. season-independent parcel -> field -> partition ----------------
    parcels = gpd.read_parquet(resolve("data/interim/vectors/reference_parcels.parquet"),
                               columns=["uid", "geometry", "province"])
    field_id = sp.parcel_fields(parcels.geometry.values, sc.get("field_link_min_overlap", 0.5))
    rep_pts = parcels.geometry.representative_point()
    fpart = sp.field_partition(rep_pts.x.to_numpy(), rep_pts.y.to_numpy(), field_id, block_assign, grid, block_px)
    uid_partition = np.zeros(int(parcels.uid.max()) + 1, np.uint8)
    uid_partition[parcels.uid.to_numpy()] = fpart[field_id]
    uid_field = np.zeros(int(parcels.uid.max()) + 1, np.int64)
    uid_field[parcels.uid.to_numpy()] = field_id
    pd.DataFrame({"uid": parcels.uid, "field_id": field_id, "partition": fpart[field_id]}).to_parquet(
        out / "parcel_partition.parquet", index=False)
    log.info(f"{len(parcels):,} parcels -> {field_id.max() + 1:,} fields")
    geom_key = np.zeros(int(parcels.uid.max()) + 1, np.int64)
    geom_key[parcels.uid.to_numpy()] = [int(hashlib.blake2b(w_, digest_size=8).hexdigest(), 16) >> 1
                                        for w_ in parcels.geometry.to_wkb()]
    key_parts: dict[int, set] = {}
    stats, audit = [], {"instances": {}}
    for sid in instances:
        sd = resolve(LABEL_ROOT) / sid
        L = read_full(sd / "labels.tif")
        V = read_full(sd / "vector_id.tif")
        S = read_full(sd / "label_source.tif")
        split, n_removed = sp.object_exclusion_fixed(part, V, uid_partition)
        ensure_dir(out / sid)
        write_raster(split, out / sid / "split.tif", grid)

        # audits
        uid_sets = {s: set(np.unique(V[(split == s) & (V > 0)]).tolist()) for s in (1, 2, 3)}
        shared_uid = {f"{a}-{b}": len(uid_sets[a] & uid_sets[b]) for a, b in [(1, 2), (1, 3), (2, 3)]}
        for s in (1, 2, 3):
            u = np.fromiter(uid_sets[s], np.int64, len(uid_sets[s]))
            for k in np.unique(geom_key[u]):
                key_parts.setdefault(("geom", int(k)), set()).add(s)
            for k in np.unique(uid_field[u]):
                key_parts.setdefault(("field", int(k)), set()).add(s)
        centers = sp.patch_center_masks(split, patch)
        foot = {s: sp.footprint_from_centers(centers[s], patch) for s in (1, 2, 3)}
        overlap_px = {f"{a}-{b}": int((foot[a] & foot[b]).sum()) for a, b in [(1, 2), (1, 3), (2, 3)]}
        outside = {PARTS: int((foot[s] & (split != s)).sum()) for s, PARTS in sp.PARTS.items()}
        audit["instances"][sid] = {"shared_parcel_ids": shared_uid, "patch_footprint_overlap_px": overlap_px,
                                   "patch_footprint_outside_own_partition_px": outside,
                                   "pixels_removed_by_object_rule": n_removed}

        labelled = (L > 0) & (L != lab["exclude_code"])
        for s, pname in sp.PARTS.items():
            in_s = split == s
            for c in codes:
                m = in_s & (L == c)
                stats.append({"instance": sid, "partition": pname, "class_code": c, "class": names[c],
                              "pixels": int(m.sum()),
                              "vector_pixels": int((m & (S == 1)).sum()),
                              "parcels": int(len(np.unique(V[m & (V > 0)]))),
                              "patch_anchors": int((centers[s] & m).sum())})
        lost = labelled & (split == 0) & (part == 0) & aoi_mask
        audit["instances"][sid]["labelled_px_lost_to_buffer"] = int(lost.sum())
        audit["instances"][sid]["labelled_px_unassigned_blocks"] = int((labelled & (block_assign.repeat(block_px, 0).repeat(block_px, 1)[:grid.height, :grid.width] == 0)).sum())
        log.info(f"{sid}: footprint overlap {overlap_px}, shared uids {shared_uid}, px removed by object rule {n_removed:,}")
        del L, V, S, split, centers, foot
        prog.step(f"audit {sid}")

    multi_key = sum(1 for k, v in key_parts.items() if k[0] == "geom" and len(v) > 1)
    multi_field = sum(1 for k, v in key_parts.items() if k[0] == "field" and len(v) > 1)
    audit["parcel_geometries_in_multiple_partitions_across_instances"] = multi_key
    audit["fields_in_multiple_partitions_across_instances"] = multi_field
    audit["n_fields"] = int(field_id.max() + 1)
    st = pd.DataFrame(stats)
    tot_ic = st.groupby(["instance", "class_code"]).pixels.transform("sum")
    st["share"] = (st.pixels / tot_ic.replace(0, np.nan)).round(4)
    st.to_csv(out / "split_stats.csv", index=False)

    # ---- 5. block table, provinces, geojson --------------------------------
    rows = []
    cent = rep_pts
    pc = ((grid.ymax - cent.y.to_numpy()) // (block_px * grid.res)).astype(int)
    pcc = ((cent.x.to_numpy() - grid.xmin) // (block_px * grid.res)).astype(int)
    prov = pd.DataFrame({"br": pc, "bc": pcc, "province": parcels.province.values})
    prov_mode = prov.groupby(["br", "bc"]).province.agg(lambda s: s.value_counts().index[0])
    for br in range(nbr):
        for bc in range(nbc):
            if aoi_frac[br, bc] == 0:
                continue
            x0 = grid.xmin + bc * block_px * grid.res
            y1 = grid.ymax - br * block_px * grid.res
            geom = box(x0, y1 - block_px * grid.res, x0 + block_px * grid.res, y1)
            r = {"block_id": f"b{br:03d}_{bc:03d}", "row": br, "col": bc,
                 "partition": sp.PARTS.get(int(block_assign[br, bc]), "unassigned"),
                 "aoi_fraction": round(float(aoi_frac[br, bc]), 3),
                 "province": prov_mode.get((br, bc), None), "geometry": geom}
            for k, c in enumerate(codes):
                r[f"px_{names[c].replace(' ', '_')}"] = int(counts[br, bc, :, k].sum())
            rows.append(r)
    blocks = gpd.GeoDataFrame(rows, crs=grid.crs)
    blocks.to_file(out / "blocks.gpkg", driver="GPKG")
    blocks.to_crs(4326).to_file(out / "blocks_wgs84.geojson", driver="GeoJSON")
    aoi.to_crs(4326).to_file(out / "aoi_wgs84.geojson", driver="GeoJSON")
    lopo = (blocks[blocks.partition != "unassigned"].groupby("province")
            [[c for c in blocks.columns if c.startswith("px_")]].sum())
    lopo.to_csv(out / "province_class_pixels.csv")

    # ---- 6. audit verdict + figures ----------------------------------------
    checks = {
        "zero_patch_footprint_overlap": all(sum(v["patch_footprint_overlap_px"].values()) == 0 for v in audit["instances"].values()),
        "patch_footprints_inside_own_partition": all(sum(v["patch_footprint_outside_own_partition_px"].values()) == 0 for v in audit["instances"].values()),
        "zero_shared_parcel_ids": all(sum(v["shared_parcel_ids"].values()) == 0 for v in audit["instances"].values()),
        "zero_parcel_geometries_across_partitions": multi_key == 0,
        "zero_fields_across_partitions": multi_field == 0,
        "every_block_single_partition": True,   # by construction (one code per block)
    }
    audit["checks"] = checks
    audit["config"] = {**sc, "buffer_half_px": half, "gap_m": 2 * half * grid.res, "block_px": block_px,
                       "patch_size": patch, "objective_initial": j0, "objective_final": j1,
                       "n_blocks_with_labels": int(has.sum()),
                       "blocks_per_partition": {p: int((assign == s).sum()) for s, p in sp.PARTS.items()},
                       "label_dependence_range_m": rng_m}
    (out / "split_audit.json").write_text(json.dumps(audit, indent=2, default=str))
    plot_split_map(blocks, aoi.to_crs(grid.crs), rep / "split_map")
    plot_split_shares(st, rep / "split_class_shares", sc["fractions"])
    prog.step("figures + audit")
    if all(checks.values()):
        prog.finish(message="leakage audit passed")
    else:
        prog.fail("leakage audit FAILED: " + ", ".join(k for k, v in checks.items() if not v))
    log.info(f"audit checks: {checks}  ({time.time() - t0:.0f}s)")
    if not all(checks.values()):
        raise SystemExit("LEAKAGE AUDIT FAILED - see split_audit.json")


if __name__ == "__main__":
    main()
