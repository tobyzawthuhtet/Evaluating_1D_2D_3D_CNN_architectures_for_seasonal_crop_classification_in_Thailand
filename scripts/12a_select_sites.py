#!/usr/bin/env python
"""Stage 12a - choose the inference sample sites (brief Part 20: "4 sample regions with high crop
density across all crop types"). Confirmed 2026-10-14: 4 sites of 15 km x 15 km (3 x 3 blocks).

* candidates: every 3 x 3 window of 5 km split blocks with >= 8 label-bearing blocks;
* score = crop km2 (Cassava + Corn + Paddy + Sugarcane, mean per season instance)
          x min(1, smallest crop km2 / 0.5)   -> dense AND every crop present;
* greedy, non-overlapping, at most one site per province.
Sites mix train / val / test blocks: map metrics are computed on held-out (val + test) pixels only.

Writes data/processed/sample_sites.gpkg, sample_sites_wgs84.geojson (+ the config block printed for
configs/experiments.yaml inference.sites). Deterministic.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from src.common.config import load_config, resolve
from src.common.grid import Grid

CROPS = ["px_Cassava", "px_Corn", "px_Paddy", "px_Sugarcane"]
SIZE = 3            # blocks per side (15 km)
N_SITES = 4
MIN_CROP_KM2 = 0.5


def main() -> None:
    cfg = load_config()
    grid = Grid.load(resolve("data/interim/grid.json"))
    bp = int(cfg["experiments"]["spatial_split"]["block_size_m"] / grid.res)
    b = gpd.read_file(resolve("data/processed/spatial_splits/blocks.gpkg"))
    n_inst = len(cfg["experiments"]["study"]["season_instances"])
    B = {(r.row, r.col): r for r in b.itertuples()}
    rows = []
    for r0 in range(0, b.row.max() + 1):
        for c0 in range(0, b.col.max() + 1):
            if (r0 + SIZE) * bp > grid.height or (c0 + SIZE) * bp > grid.width:
                continue
            cells = [B.get((r0 + i, c0 + j)) for i in range(SIZE) for j in range(SIZE)]
            have = [c for c in cells if c is not None]
            if len(have) < SIZE * SIZE - 1:
                continue
            km = {k[3:]: sum(getattr(c, k) for c in have) / 1e4 / n_inst for k in CROPS}
            parts = pd.Series([c.partition for c in have]).value_counts().to_dict()
            rows.append({"block_row0": r0, "block_col0": c0, "province": pd.Series([c.province for c in have]).mode()[0],
                         **{f"{k}_km2": v for k, v in km.items()}, "crop_km2": sum(km.values()),
                         "min_crop_km2": min(km.values()), "n_test": parts.get("test", 0),
                         "n_val": parts.get("val", 0), "n_train": parts.get("train", 0)})
    d = pd.DataFrame(rows)
    d["score"] = d.crop_km2 * np.minimum(1.0, d.min_crop_km2 / MIN_CROP_KM2)
    d = d.sort_values(["score", "block_row0", "block_col0"], ascending=[False, True, True])
    pick = []
    for r in d.itertuples():
        overlap = any(abs(r.block_row0 - p.block_row0) < SIZE and abs(r.block_col0 - p.block_col0) < SIZE for p in pick)
        if not overlap and all(p.province != r.province for p in pick):
            pick.append(r)
        if len(pick) == N_SITES:
            break
    s = pd.DataFrame(pick).drop(columns="Index")
    s["name"] = "site_" + s.province.str.replace(" ", "_")
    s["size_blocks"] = SIZE
    s["row0"], s["col0"] = s.block_row0 * bp, s.block_col0 * bp
    s["size_px"] = SIZE * bp
    geoms = []
    for r in s.itertuples():
        x0 = grid.xmin + r.col0 * grid.res
        y1 = grid.ymax - r.row0 * grid.res
        geoms.append(box(x0, y1 - r.size_px * grid.res, x0 + r.size_px * grid.res, y1))
    g = gpd.GeoDataFrame(s, geometry=geoms, crs=grid.crs)
    g.to_file(resolve("data/processed/sample_sites.gpkg"), driver="GPKG")
    g.to_crs(4326).to_file(resolve("data/processed/sample_sites_wgs84.geojson"), driver="GeoJSON")
    pd.set_option("display.width", 200)
    print(s[["name", "block_row0", "block_col0", "Cassava_km2", "Corn_km2", "Paddy_km2", "Sugarcane_km2",
             "crop_km2", "n_test", "n_val", "n_train"]].round(2).to_string(index=False))
    print("\nconfigs/experiments.yaml -> inference.sites:")
    for r in s.itertuples():
        print(f"    - {{name: {r.name}, block_row0: {r.block_row0}, block_col0: {r.block_col0}, size_blocks: {SIZE}}}")


if __name__ == "__main__":
    main()
