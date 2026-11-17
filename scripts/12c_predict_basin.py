#!/usr/bin/env python
"""Stage 12c - wall-to-wall crop maps of the whole river basin (AOI) for selected Experiment A models.

    python scripts/12c_predict_basin.py --seasons wet --models cnn2d cnn3d cnn3d_doy     # tiles (resumable)
    python scripts/12c_predict_basin.py --seasons wet --models cnn2d cnn3d cnn3d_doy --mosaic

The basin is cut into 15 km x 15 km tiles (3 x 3 spatial-split blocks, the size of the inference sites) that
touch the AOI; every tile is predicted with exactly the site procedure of stage 12 (src/evaluation/region_predict.py
predict_site: every pixel from its own 8 x 8 patch, training preprocessing). Per tile only the class map and the
max probability (uint8, 0-100) are kept - the site quick-looks, float32 confidence and reference layers are
dropped to save space. A tile is claimed with a lock file, so several processes / jobs share the work.
--mosaic merges the tiles into one GeoTIFF per (instance, model), clipped to the AOI (0 = no data / outside):

  outputs/basin/<instance>/<model>.tif          uint8 class codes (7-class schema), deflate, tiled
  outputs/basin/<instance>/<model>_pmax.tif     uint8 max probability x 100
  outputs/basin/<instance>/<model>.png          quick-look (1/10 resolution)
  outputs/basin/<instance>/<model>.json         area shares, tiles, mean max probability
Accuracy is not reported here: most basin pixels are unlabelled (use stage 11 / the site maps for accuracy).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# rasterio (GDAL) before pyarrow (via pandas): same heap-corruption guard as scripts/03_harmonize_labels.py
import rasterio  # noqa: F401  (import order)
import numpy as np
import pandas as pd

from src.common.config import ensure_dir, load_config, resolve
from src.common.grid import Grid
from src.common.logging_utils import get_logger
from src.common.safe_io import local_scratch, publish
from src.evaluation.loader import run_spec
from src.evaluation.region_predict import model_key, predict_site

OUT = "outputs/basin"
TILE_BLOCKS = 3


def _stage12():
    spec = importlib.util.spec_from_file_location("predict_regions", Path(__file__).parent / "12_predict_regions.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def basin_tiles(cfg) -> tuple[list[dict], object, Grid]:
    """15 km tiles (3 x 3 blocks) whose footprint intersects the AOI, and the AOI geometry in the grid CRS."""
    import geopandas as gpd
    from shapely.geometry import box
    from shapely.ops import unary_union

    grid = Grid.load(resolve("data/interim/grid.json"))
    bpx = int(cfg["experiments"]["spatial_split"]["block_size_m"] / grid.res)
    aoi = unary_union(gpd.read_file(resolve("data/interim/aoi.gpkg")).to_crs(grid.crs).geometry.values)
    nr, nc = -(-grid.height // bpx), -(-grid.width // bpx)
    tiles = []
    for br in range(0, nr, TILE_BLOCKS):
        for bc in range(0, nc, TILE_BLOCKS):
            x0, y1 = grid.xmin + bc * bpx * grid.res, grid.ymax - br * bpx * grid.res
            fp = box(x0, y1 - TILE_BLOCKS * bpx * grid.res, x0 + TILE_BLOCKS * bpx * grid.res, y1)
            if fp.intersects(aoi):
                tiles.append({"name": f"tile_r{br:03d}_c{bc:03d}", "block_row0": br, "block_col0": bc,
                              "size_blocks": TILE_BLOCKS})
    return tiles, aoi, grid


def predict_tiles(args, cfg, log) -> None:
    import torch

    s12 = _stage12()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tiles, _, _ = basin_tiles(cfg)
    if args.limit_tiles:                          # smoke test: the first N tiles (kept: they are normal results)
        tiles = tiles[:args.limit_tiles]
    runs = s12.load_runs("A")
    runs["model_key"] = [model_key(run_spec(r)) for _, r in runs.iterrows()]
    runs = runs[runs.model_key.isin(args.models)]
    insts = [i for y in ("2022", "2023") for s in args.seasons for i in cfg["experiments"]["study"]["season_instances"]
             if i == f"{s}_{y}" and (not args.years or y in args.years)]
    log.info(f"basin: {len(tiles)} tiles x {len(insts)} instances {insts}; models {sorted(runs.model_key.unique())}; {dev}")
    for iid in insts:
        season_runs = runs[runs.season == iid.split("_")[0]]
        keys = set(season_runs.model_key)
        for t in tiles:
            remote = ensure_dir(f"{OUT}/{iid}/tiles/{t['name']}")
            done = {k for k in keys if (remote / f"{k}.tif").exists()}
            if done >= keys:
                continue
            lock = remote / ".lock"
            if not s12.claim(lock):
                continue
            local = ensure_dir(local_scratch() / "basin" / iid / t["name"])
            try:
                t0 = time.time()

                def on_model(k, rec, _local=local, _remote=remote):
                    with rasterio.open(_local / f"{k}_conf.tif") as src:      # max probability -> uint8 0..100
                        pmax, prof = src.read(1), src.profile
                    prof.update(dtype="uint8", count=1, nodata=255)
                    with rasterio.open(_local / f"{k}_pmax.tif", "w", **prof) as dst:
                        dst.write(np.where(np.isfinite(pmax), np.round(100 * pmax), 255).astype(np.uint8), 1)
                    for name in (f"{k}_pmax.tif", f"{k}.json", f"{k}.tif"):    # class map last: marks the model done
                        publish(_local / name, _remote / name)

                predict_site(iid, t, season_runs, cfg, local, dev, log=log.info, skip=done, on_model=on_model)
                log.info(f"{iid}/{t['name']}: {len(keys - done)} models in {time.time() - t0:.0f}s")
            finally:
                lock.unlink(missing_ok=True)
                shutil.rmtree(local, ignore_errors=True)


def mosaic(args, cfg, log) -> None:
    from matplotlib.colors import to_rgba
    from rasterio.features import geometry_mask
    from rasterio.merge import merge

    tiles, aoi, grid = basin_tiles(cfg)
    classes = {c["code"]: c for c in cfg["labels"]["classes"]}
    for iid in cfg["experiments"]["study"]["season_instances"]:
        if iid.split("_")[0] not in args.seasons or (args.years and iid.split("_")[1] not in args.years):
            continue
        for k in args.models:
            out = ensure_dir(f"{OUT}/{iid}")
            for suffix, nodata in (("", 0), ("_pmax", 255)):
                fs = [resolve(f"{OUT}/{iid}/tiles/{t['name']}/{k}{suffix}.tif") for t in tiles]
                have = [f for f in fs if f.exists()]
                if len(have) < len(fs):
                    log.warning(f"{iid}/{k}{suffix}: {len(fs) - len(have)} of {len(fs)} tiles missing - not mosaicked")
                    break
                arr, tr = merge([str(f) for f in have], bounds=(grid.xmin, grid.ymax - grid.height * grid.res,
                                                                 grid.xmin + grid.width * grid.res, grid.ymax),
                                indexes=[1], nodata=nodata)
                a = arr[0]
                outside = geometry_mask([aoi], out_shape=a.shape, transform=tr)        # True outside the AOI
                a[outside] = nodata
                prof = {"driver": "GTiff", "height": a.shape[0], "width": a.shape[1], "count": 1, "dtype": "uint8",
                        "crs": grid.crs, "transform": tr, "nodata": nodata, "compress": "deflate", "tiled": True,
                        "blockxsize": 512, "blockysize": 512, "BIGTIFF": "IF_SAFER"}
                dst_p = out / f"{k}{suffix}.tif"
                with rasterio.open(dst_p, "w", **prof) as dst:
                    dst.write(a, 1)
                    if not suffix:
                        dst.write_colormap(1, {c: tuple(int(255 * v) for v in to_rgba(classes[c]["color"]))
                                               for c in classes})
                if not suffix:
                    valid = a > 0
                    names = {c: classes[c]["name"] for c in classes}
                    rec = {"instance": iid, "model_key": k, "tiles": len(have), "valid_pixels": int(valid.sum()),
                           "area_km2": float(valid.sum() * grid.res ** 2 / 1e6),
                           "area_share": {names[c]: float((a == c).sum() / max(1, valid.sum())) for c in names
                                          if (a == c).any()}}
                    _quicklook(a, classes, out / f"{k}.png")
                else:
                    rec["mean_max_probability"] = float(a[a != 255].mean() / 100) if (a != 255).any() else None
                    (out / f"{k}.json").write_text(json.dumps(rec, indent=1))
                    log.info(f"{iid}/{k}: mosaic {a.shape}, {rec['area_km2']:.0f} km2 -> {out}")


def _quicklook(a: np.ndarray, classes: dict, path: Path, step: int = 10) -> None:
    import matplotlib
    import matplotlib.pyplot as plt

    small = a[::step, ::step]
    rgba = np.ones(small.shape + (4,))
    for c, cl in classes.items():
        rgba[small == c] = matplotlib.colors.to_rgba(cl["color"])
    plt.imsave(path, rgba)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seasons", nargs="+", default=["cool", "hot", "wet"])
    ap.add_argument("--years", nargs="+", help="crop years (default both)")
    ap.add_argument("--models", nargs="+", default=["cnn2d", "cnn3d", "cnn3d_doy"], help="Experiment A model keys")
    ap.add_argument("--mosaic", action="store_true", help="merge finished tiles into basin GeoTIFFs")
    ap.add_argument("--list", action="store_true", help="only print the tiles")
    ap.add_argument("--limit-tiles", type=int, help="predict only the first N tiles (smoke test)")
    args = ap.parse_args()
    cfg = load_config()
    log = get_logger("12c_predict_basin", per_host=True)
    if args.list:
        tiles, aoi, _ = basin_tiles(cfg)
        print(f"{len(tiles)} tiles of {TILE_BLOCKS}x{TILE_BLOCKS} blocks; AOI {aoi.area / 1e6:.0f} km2")
        return
    mosaic(args, cfg, log) if args.mosaic else predict_tiles(args, cfg, log)


if __name__ == "__main__":
    main()
