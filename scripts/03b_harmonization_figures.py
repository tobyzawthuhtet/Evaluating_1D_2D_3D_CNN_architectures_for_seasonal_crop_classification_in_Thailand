#!/usr/bin/env python
"""Stage 03b - redraw the harmonisation figures from the existing label rasters (no re-harmonisation).

    python scripts/03b_harmonization_figures.py --fetch-basemap     # download the OpenStreetMap tiles once (s_download)
    python scripts/03b_harmonization_figures.py                     # all season instances (cached basemaps)
    python scripts/03b_harmonization_figures.py --instances wet_2023 --no-basemap

Same panels as stage 03 (vector labels | ESRI LULC | harmonised label | label source), full extent and a zoom
window chosen as in stage 03 (most distinct classes), current layout and class colours. Unlabelled pixels are
transparent over an OpenStreetMap basemap (zoom 11 for the full extent, zoom 14 for the 6 km zoom windows), legends
inside each map. Tiles: tile.openstreetmap.org (usage policy: identifying User-Agent, low request rate, cached);
attribution "© OpenStreetMap contributors" on every figure.
Outputs: outputs/reports/labels/harmonization_<instance>_{overview,zoom}.{png,pdf};
         basemap cache outputs/basin/basemap_osm_z11.tif, outputs/basin/basemap_osm_z14_<row>_<col>.tif
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rasterio
import numpy as np
from rasterio.transform import Affine

from src.common.config import ensure_dir, load_config, resolve
from src.common.grid import Grid
from src.labels.harmonize_classes import class_tables
from src.visualization.data_diagnostics import plot_harmonization

OSM = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
ATTRIBUTION = "Basemap © OpenStreetMap contributors (openstreetmap.org/copyright)"
R = 6378137.0
DECIMATE = 20                                     # as plot_harmonization's full-extent panels


def _tile_xy(lon: float, lat: float, z: int) -> tuple[int, int]:
    n = 2 ** z
    return int((lon + 180) / 360 * n), int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)


def fetch_osm(bounds_wgs84, z: int, out: Path, log=print) -> None:
    """OpenStreetMap XYZ tiles covering bounds (w, s, e, n) -> one Web Mercator RGB GeoTIFF (cached)."""
    import requests
    from PIL import Image
    from rasterio.transform import from_origin

    w, s, e, n = bounds_wgs84
    x0, y0 = _tile_xy(w, n, z)
    x1, y1 = _tile_xy(e, s, z)
    img = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256, 3), np.uint8)
    sess = requests.Session()
    sess.headers["User-Agent"] = "thai-crop-model research figures (CMCC; one-off cached download)"
    for ty in range(y0, y1 + 1):
        for tx in range(x0, x1 + 1):
            for k in range(4):
                try:
                    r = sess.get(OSM.format(z=z, x=tx, y=ty), timeout=30)
                    r.raise_for_status()
                    tile = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
                    break
                except Exception:
                    if k == 3:
                        raise
                    time.sleep(2 * (k + 1))
            img[(ty - y0) * 256:(ty - y0 + 1) * 256, (tx - x0) * 256:(tx - x0 + 1) * 256] = tile
            time.sleep(0.2)                       # OSM usage policy: low request rate
    res = 2 * math.pi * R / (256 * 2 ** z)
    left, top = -math.pi * R + x0 * 256 * res, math.pi * R - y0 * 256 * res
    prof = {"driver": "GTiff", "height": img.shape[0], "width": img.shape[1], "count": 3, "dtype": "uint8",
            "crs": "EPSG:3857", "transform": from_origin(left, top, res, res), "compress": "deflate"}
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out, "w", **prof) as dst:
        dst.write(img.transpose(2, 0, 1))
    log(f"OSM basemap: {(x1 - x0 + 1) * (y1 - y0 + 1)} tiles (zoom {z}) -> {out}")


def warp_basemap(path: Path, dst_tr, shape, crs) -> np.ndarray:
    """Cached Web Mercator RGB basemap -> the panel's pixel grid (grid CRS)."""
    from rasterio.enums import Resampling
    from rasterio.warp import reproject

    with rasterio.open(path) as src:
        out = np.full((3,) + tuple(shape), 255, np.uint8)
        for b in range(3):
            reproject(src.read(b + 1), out[b], src_transform=src.transform, src_crs=src.crs, dst_transform=dst_tr,
                      dst_crs=crs, resampling=Resampling.bilinear)
    return out.transpose(1, 2, 0)


def main() -> None:
    from rasterio.warp import transform_bounds

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", nargs="+")
    ap.add_argument("--fetch-basemap", action="store_true", help="download missing OSM tiles (s_download queue)")
    ap.add_argument("--no-basemap", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    spec = importlib.util.spec_from_file_location("s03", Path(__file__).parent / "03_harmonize_labels.py")
    s03 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s03)
    classes = class_tables(cfg["labels"])
    grid = Grid.load(resolve("data/interim/grid.json"))
    rep_dir = ensure_dir(Path(cfg["project"]["paths"]["reports"]) / "labels")
    cache = ensure_dir("outputs/basin")
    h, w = grid.height // DECIMATE, grid.width // DECIMATE
    ov_tr = grid.transform * Affine.scale(grid.width / w, grid.height / h)
    ov_p = cache / "basemap_osm_z11.tif"
    use_bm = not args.no_basemap
    if use_bm and args.fetch_basemap and not ov_p.exists():
        fetch_osm(transform_bounds(grid.crs, "EPSG:4326", *grid.bounds), 11, ov_p)
    ov_bm = warp_basemap(ov_p, ov_tr, (h, w), grid.crs) if use_bm and ov_p.exists() else None
    for iid in args.instances or cfg["experiments"]["study"]["season_instances"]:
        sd = resolve(f"data/interim/harmonized_labels/{iid}")
        att = ATTRIBUTION if ov_bm is not None else ""
        plot_harmonization(sd, classes, rep_dir / f"harmonization_{iid}_overview", title=f"{iid} - full extent",
                           basemap=ov_bm, attribution=att)
        win = s03.pick_zoom_window(sd, grid, size=min(600, grid.width))
        z_tr = grid.transform * Affine.translation(win.col_off, win.row_off)
        z_bounds = (z_tr.c, z_tr.f - win.height * grid.res, z_tr.c + win.width * grid.res, z_tr.f)
        z_p = cache / f"basemap_osm_z14_{int(win.row_off)}_{int(win.col_off)}.tif"
        if use_bm and args.fetch_basemap and not z_p.exists():
            fetch_osm(transform_bounds(grid.crs, "EPSG:4326", *z_bounds), 14, z_p)
        z_bm = warp_basemap(z_p, z_tr, (int(win.height), int(win.width)), grid.crs) if use_bm and z_p.exists() else None
        plot_harmonization(sd, classes, rep_dir / f"harmonization_{iid}_zoom", window=win,
                           title=f"{iid} - zoom {win.width * grid.res / 1000:.0f} km", basemap=z_bm,
                           attribution=ATTRIBUTION if z_bm is not None else "")
        print(f"{iid}: overview + zoom -> {rep_dir} (basemap: overview {ov_bm is not None}, zoom {z_bm is not None})")


if __name__ == "__main__":
    main()
