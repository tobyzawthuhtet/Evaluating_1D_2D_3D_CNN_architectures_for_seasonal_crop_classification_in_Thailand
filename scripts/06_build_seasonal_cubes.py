#!/usr/bin/env python
"""Stage 06 - stack weekly composites into one datacube per season instance.

data/processed/cubes/<instance>.zarr
  data     (T, 6, H, W) int16  NDVI, EVI, SAVI, NDWI (x1e4), VV, VH (dB x100); -32768 = no observation
  obs_day  (T, 2, H, W) int16  day of season (0 = season start) of the S2 / S1 observation used
Attributes: bands, scales, week_start dates, week-centre day-of-year, grid.

The cube keeps the RAW weekly composites (gaps included). Gap filling and
Butterworth smoothing (src/features/temporal.py) happen at sample / inference
time so that truncated-season experiments never see later observations.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import rasterio
import rasterio.errors
import zarr
from numcodecs import Blosc
from rasterio.windows import Window

from src.common.config import ensure_dir, load_config, resolve
from src.common.grid import Grid
from src.common.logging_utils import get_logger
from src.common.progress import Progress, unit_event
from src.common.seasons import parse_instance_id
from src.preprocessing.weekly_composite import NODATA, S1_SCALE, S2_SCALE

BANDS = ["NDVI", "EVI", "SAVI", "NDWI", "VV", "VH"]
CHUNK = 250          # divides the 500 px split blocks -> one block = 2 x 2 chunks, no shared chunks


def _fill_block(zpath: str, weekly_root: str, iid: str, T: int, r0: int, r1: int, c0: int, c1: int,
                week_off: list[int], stage: str, unit: str, partition: str, verify_only: bool = False) -> dict:
    unit_event(stage, unit, "loading", partition=partition)
    try:
        res = _fill_window(zpath, weekly_root, iid, T, r0, r1, c0, c1, week_off, verify_only)
    except Exception as e:
        unit_event(stage, unit, "failed", partition=partition, error=str(e)[:200])
        raise
    unit_event(stage, unit, "done", partition=partition, repaired=res["repaired"])
    return res


def _expected(weekly_root, iid, T, r0, r1, c0, c1, week_off):
    """Cube content of one window, rebuilt from the (checksum-verified) weekly GeoTIFFs."""
    h, W = r1 - r0, c1 - c0
    data = np.full((T, 6, h, W), NODATA, np.int16)
    obs = np.full((T, 2, h, W), NODATA, np.int16)
    for t in range(T):
        for k, (sensor, bsl) in enumerate((("s2", slice(0, 4)), ("s1", slice(4, 6)))):
            p = Path(weekly_root) / sensor / iid / f"w{t:02d}.tif"
            if not p.exists():
                continue
            nb = 4 if sensor == "s2" else 2
            a = _read_retry(p, list(range(1, nb + 2)), Window(c0, r0, W, h))
            data[t, bsl] = a[:nb]
            od = a[nb]
            obs[t, k] = np.where(od != NODATA, od + week_off[t], NODATA)
    return data, obs


def _read_retry(path, bands, window, attempts: int = 5):
    """Windowed read that retries transient NAS errors ('Remote I/O error')."""
    for k in range(attempts):
        try:
            with rasterio.open(path) as s:
                return s.read(bands, window=window)
        except rasterio.errors.RasterioIOError:
            if k == attempts - 1:
                raise
            time.sleep(2 * (k + 1))


def _matches(g, r0, r1, c0, c1, data, obs) -> bool:
    try:
        return (np.array_equal(g["data"][:, :, r0:r1, c0:c1], data)
                and np.array_equal(g["obs_day"][:, :, r0:r1, c0:c1], obs))
    except Exception:            # undecodable chunk (corrupt write on the NAS)
        return False


def _fill_window(zpath, weekly_root, iid, T, r0, r1, c0, c1, week_off, verify_only=False, attempts=3) -> dict:
    """Write one block and read it back; zstd/blosc has no checksum, and the NFS
    mounts have corrupted writes, so every block is compared with its source.
    ``verify_only`` first checks the existing block and rewrites it only on mismatch."""
    g = zarr.open_group(zpath, mode="r+")
    data, obs = _expected(weekly_root, iid, T, r0, r1, c0, c1, week_off)
    if verify_only and _matches(g, r0, r1, c0, c1, data, obs):
        return {"repaired": False, "attempts": 0}
    for k in range(1, attempts + 1):
        g["data"][:, :, r0:r1, c0:c1] = data
        g["obs_day"][:, :, r0:r1, c0:c1] = obs
        if _matches(g, r0, r1, c0, c1, data, obs):
            return {"repaired": verify_only, "attempts": k}
    raise IOError(f"block rows {r0}:{r1} cols {c0}:{c1} still differs from source after {attempts} writes")


PART_ORDER = {"train": 0, "val": 1, "test": 2}


def blocks_in_order(H: int, W: int, test: bool):
    """Grid blocks aligned with the spatial-split blocks, train -> val -> test -> rest."""
    bp = int(load_config()["experiments"]["spatial_split"]["block_size_m"] / 10)
    part = {}
    p = resolve("data/processed/spatial_splits/blocks.gpkg")
    if p.exists() and not test:
        import geopandas as gpd

        b = gpd.read_file(p, ignore_geometry=True)
        part = dict(zip(b["block_id"], b["partition"]))
    out = []
    for r in range(0, (H + bp - 1) // bp):
        for c in range(0, (W + bp - 1) // bp):
            bid = f"b{r:03d}_{c:03d}"
            out.append((bid, part.get(bid, "outside"), r * bp, min(H, (r + 1) * bp), c * bp, min(W, (c + 1) * bp)))
    return sorted(out, key=lambda t: PART_ORDER.get(t[1], 3))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", nargs="+")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--test", action="store_true", help="use data/interim/weekly_test (small window)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify", action="store_true",
                    help="check every block of finished cubes against the weekly composites; rewrite mismatches")
    args = ap.parse_args()

    cfg = load_config()
    log = get_logger("06_build_seasonal_cubes")
    weekly_root = resolve("data/interim/weekly_test" if args.test else "data/interim/weekly")
    out_root = ensure_dir("data/processed/cubes_test" if args.test else "data/processed/cubes")
    instances = args.instances or cfg["experiments"]["study"]["season_instances"]
    steps = cfg["preprocessing"]["temporal"]["timesteps"]
    prog = Progress("seasonal_cubes" + ("_verify" if args.verify else "") + ("_test" if args.test else ""), len(instances), group="Feature calculation", meta={"test": args.test})
    for iid in instances:
        si = parse_instance_id(iid, cfg["labels"]["seasons"])
        bins = si.weekly_bins()
        T = len(bins)
        if T != steps[si.season]:
            raise ValueError(f"{iid}: {T} weekly bins but config timesteps = {steps[si.season]}")
        zpath = out_root / f"{iid}.zarr"
        if args.verify:
            if not (zpath / ".complete").exists():
                log.warning(f"{iid}: no finished cube to verify")
                prog.step(iid)
                continue
            if (zpath / ".verified").exists() and not args.force:
                log.info(f"{iid}: already verified, skipped")
                prog.step(iid)
                continue
            g = zarr.open_group(str(zpath), mode="r")
            T_, _, H, W = g["data"].shape
            week_off = list(g.attrs["week_offset_days"])
            stage = "seasonal_cubes_verify" + ("_test" if args.test else "")
            n_rep, n_blk = 0, 0
            with ProcessPoolExecutor(args.workers) as ex:
                futs = {ex.submit(_fill_block, str(zpath), str(weekly_root), iid, T, r0, r1, c0, c1, week_off,
                                  stage, f"{iid}/{bid}", part, True): bid
                        for bid, part, r0, r1, c0, c1 in blocks_in_order(H, W, args.test)}
                for f in as_completed(futs):
                    res = f.result()
                    n_blk += 1
                    if res["repaired"]:
                        n_rep += 1
                        log.warning(f"{iid}/{futs[f]}: block differed from source -> rewritten and re-checked")
            (zpath / ".verified").write_text(json.dumps({"blocks": n_blk, "repaired": n_rep, "time": time.time()}))
            log.info(f"{iid}: verified {n_blk} blocks against weekly composites, {n_rep} repaired")
            prog.item(iid, "done", repaired=n_rep)
            prog.step(iid, message=f"{iid}: {n_rep} of {n_blk} blocks repaired")
            continue
        if (zpath / ".complete").exists() and not args.force:
            log.info(f"{iid}: cube exists, skipped")
            prog.step(iid)
            continue
        ref = next(iter(sorted(weekly_root.glob(f"s2/{iid}/w*.tif"))), None) or next(iter(sorted(weekly_root.glob(f"s1/{iid}/w*.tif"))), None)
        if ref is None:
            log.warning(f"{iid}: no weekly composites found under {weekly_root}")
            prog.item(iid, "failed", error="no weekly composites")
            prog.step(iid)
            continue
        with rasterio.open(ref) as s:
            H, W, tr, crs = s.height, s.width, s.transform, s.crs.to_string()
        missing = {sen: [t for t in range(T) if not (weekly_root / sen / iid / f"w{t:02d}.tif").exists()] for sen in ("s2", "s1")}
        comp = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
        g = zarr.open_group(str(zpath), mode="w")
        g.create_dataset("data", shape=(T, 6, H, W), chunks=(T, 6, CHUNK, CHUNK), dtype="i2", fill_value=NODATA, compressor=comp)
        g.create_dataset("obs_day", shape=(T, 2, H, W), chunks=(T, 2, CHUNK, CHUNK), dtype="i2", fill_value=NODATA, compressor=comp)
        week_off = [int((b - si.start).days) for b in bins]
        centres = [b + (min(b + np.timedelta64(7, "D"), si.end) - b) / 2 for b in bins]
        g.attrs.update({
            "instance": iid, "bands": BANDS, "scale": [S2_SCALE] * 4 + [S1_SCALE] * 2, "nodata": NODATA,
            "units": ["index"] * 4 + ["dB"] * 2, "obs_day_sensors": ["s2", "s1"],
            "season_start": str(si.start.date()), "season_end": str(si.end.date()),
            "week_start": [str(b.date()) for b in bins], "week_offset_days": week_off,
            "week_centre_doy": [int(c.dayofyear) for c in centres],
            "crs": crs, "transform": list(tr)[:6], "missing_weeks": missing,
            "composite_rule": "last valid observation per pixel within each 7-day bin",
            "gap_filling": "none in cube; applied at sample/inference time (src/features/temporal.py)",
        })
        stage = "seasonal_cubes" + ("_test" if args.test else "")
        with ProcessPoolExecutor(args.workers) as ex:
            futs = [ex.submit(_fill_block, str(zpath), str(weekly_root), iid, T, r0, r1, c0, c1, week_off,
                              stage, f"{iid}/{bid}", part)
                    for bid, part, r0, r1, c0, c1 in blocks_in_order(H, W, args.test)]
            for f in as_completed(futs):
                f.result()
        (zpath / ".complete").write_text(json.dumps({"missing_weeks": missing}))
        (zpath / ".verified").write_text(json.dumps({"blocks": len(futs), "repaired": 0, "time": time.time(),
                                                      "note": "every block read back and compared at write time"}))
        log.info(f"{iid}: cube {T}x6x{H}x{W} -> {zpath}; missing weeks {missing}")
        prog.item(iid, "done")
        prog.step(iid)
    prog.finish()


if __name__ == "__main__":
    main()
