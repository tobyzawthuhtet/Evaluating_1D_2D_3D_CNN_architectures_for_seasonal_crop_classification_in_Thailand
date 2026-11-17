#!/usr/bin/env python
"""Stage 08b - inputs for phenological stage detection (DoY features v3) per sample.

The training patches (stage 08) hold weekly composite values but not WHEN each value was observed,
and nothing from the preceding season. For every sample anchor this extracts from the verified cubes:
  cur_obsday   (N, T)        day of season (0 = season start) of the S2 observation used each week
                             at the anchor; -1 = no observation that week
  prev_ndvi    (N, Tp, 8, 8) NDVI x1e4 of the anchor footprint in the PREVIOUS season instance
                             (-32768 = gap); all -32768 when there is no previous instance in the cubes
  prev_obsday  (N, Tp)       as cur_obsday, previous season
  cur_start, prev_start (N,) season start dates as days since 1970-01-01
Previous instances: hot<-cool (same year), wet<-hot (same year), cool_Y<-wet_(Y-1). cool_2022 has no
previous instance (wet_2021 is outside the cubes) - its samples get no history.
Only the PAST season is used: the next season is not available when a season is classified.

Outputs: data/processed/samples/<season>_<split>_pheno.npz (built locally, published with SHA-256).
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import zarr

from src.common.config import load_config, resolve
from src.common.logging_utils import get_logger
from src.common.safe_io import local_scratch, publish

NODATA = -32768
PREV = {"cool": ("wet", -1), "hot": ("cool", 0), "wet": ("hot", 0)}


def prev_instance(iid: str) -> str:
    s, y = iid.split("_")
    ps, dy = PREV[s]
    return f"{ps}_{int(y) + dy}"


def read_anchor_series(g, idx: pd.DataFrame, with_patch: bool, workers: int = 16):
    """obs_day[:, 0] at the anchors (and the NDVI 8x8 footprint) from one cube, one read per chunk."""
    d, o = g["data"], g["obs_day"]
    T, ch = d.shape[0], d.chunks[2]
    n = len(idx)
    obs = np.full((n, T), -1, np.int16)
    nd = np.full((n, T, 8, 8), NODATA, np.int16) if with_patch else None
    rows, cols = idx.row.to_numpy(), idx.col.to_numpy()
    key = (rows // ch) * 100000 + (cols // ch)
    groups = pd.Series(np.arange(n)).groupby(key).indices

    def work(k):
        ii = groups[k]
        r, c = rows[ii], cols[ii]
        r0, r1, c0, c1 = r.min() - 4, r.max() + 4, c.min() - 4, c.max() + 4
        for a in range(5):
            try:
                ob = o[:, 0, r0:r1, c0:c1]
                blk = d[:, 0, r0:r1, c0:c1] if with_patch else None
                break
            except (OSError, RuntimeError):
                if a == 4:
                    raise
                time.sleep(2 * (a + 1))
        for j, rr, cc in zip(ii, r - r0, c - c0):
            v = ob[:, rr, cc]
            obs[j] = np.where(v == NODATA, -1, v)
            if with_patch:
                nd[j] = blk[:, rr - 4:rr + 4, cc - 4:cc + 4]

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, list(groups)))
    return obs, nd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seasons", nargs="+", default=["cool", "hot", "wet"])
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    log = get_logger("08b_extract_pheno_inputs", per_host=True)
    nas = resolve("data/processed/samples")
    work = local_scratch() / "samples"
    work.mkdir(parents=True, exist_ok=True)
    all_inst = set(cfg["experiments"]["study"]["season_instances"])
    for season in a.seasons:
        Tp = cfg["preprocessing"]["temporal"]["timesteps"][PREV[season][0]]
        for split in a.splits:
            name = f"{season}_{split}_pheno.npz"
            if (nas / f"{name}.sha256").exists() and not a.force:
                log.info(f"{name}: exists, skipped")
                continue
            t0 = time.time()
            idx = pd.read_parquet(nas / f"{season}_{split}_index.parquet")
            n = len(idx)
            T = cfg["preprocessing"]["temporal"]["timesteps"][season]
            cur_obs = np.full((n, T), -1, np.int16)
            prev_nd = np.full((n, Tp, 8, 8), NODATA, np.int16)
            prev_obs = np.full((n, Tp), -1, np.int16)
            cur_start = np.zeros(n, np.int32)
            prev_start = np.zeros(n, np.int32)
            for iid, sub in idx.groupby("instance"):
                ii = sub.index.to_numpy()
                g = zarr.open_group(str(resolve(f"data/processed/cubes/{iid}.zarr")), "r")
                cur_start[ii] = (pd.Timestamp(g.attrs["season_start"]) - pd.Timestamp("1970-01-01")).days
                cur_obs[ii] = read_anchor_series(g, sub, False)[0]
                pi = prev_instance(iid)
                if pi in all_inst and resolve(f"data/processed/cubes/{pi}.zarr/.verified").exists():
                    gp = zarr.open_group(str(resolve(f"data/processed/cubes/{pi}.zarr")), "r")
                    prev_start[ii] = (pd.Timestamp(gp.attrs["season_start"]) - pd.Timestamp("1970-01-01")).days
                    po, pn = read_anchor_series(gp, sub, True)
                    prev_obs[ii], prev_nd[ii] = po, pn
                    log.info(f"{name}: {iid} <- previous {pi}: {len(sub):,} anchors")
                else:
                    prev_start[ii] = -1
                    log.info(f"{name}: {iid}: no previous instance in the cubes -> no history")
            np.savez(work / name, cur_obsday=cur_obs, prev_ndvi=prev_nd, prev_obsday=prev_obs,
                     cur_start=cur_start, prev_start=prev_start)
            publish(work / name, nas / name)
            (work / name).unlink(missing_ok=True)
            log.info(f"{name}: {n:,} samples in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
