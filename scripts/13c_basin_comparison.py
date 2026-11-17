#!/usr/bin/env python
"""Stage 13c - whole-basin comparison figures: reference labels and every model's map on a satellite basemap.

    python scripts/13c_basin_comparison.py --fetch-basemap          # download the Esri World Imagery basemap once
    python scripts/13c_basin_comparison.py                          # figures for every instance in outputs/basin/
    python scripts/13c_basin_comparison.py --no-basemap             # layout preview without imagery (offline)

One figure per season instance, 2 x 4 panels: satellite | reference | the 6 Experiment A models (stage 12c mosaics).
Maps are drawn at 80 m (1/8 of the 10 m grid), warped to Web Mercator (the basemap's CRS), clipped to the basin and
overlaid on Esri World Imagery (attribution printed on the figure). Unlabelled reference pixels are transparent.
The basemap download needs internet: run --fetch-basemap on the s_download queue (cached afterwards).
Outputs: outputs/figures/maps/basin/basin_<instance>.{png,pdf}; basemap cache outputs/basin/basemap_esri_z<z>.tif
"""
from __future__ import annotations

import argparse
import io
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rasterio
import numpy as np

from src.common.config import ensure_dir, load_config, resolve
from src.common.grid import Grid
from src.labels.harmonize_classes import class_tables

ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
ATTRIBUTION = "Basemap: Esri World Imagery (Esri, Maxar, Earthstar Geographics, GIS User Community)"
ZOOM = 11
STEP = 8
MODELS = [("cnn1d", "1D CNN"), ("cnn1d_lstm", "1D CNN-LSTM"), ("cnn2d", "2D CNN"), ("cnn3d", "3D CNN"),
          ("cnn3d_doy", "3D CNN + DoY"), ("random_forest", "Random Forest")]
R = 6378137.0


def _tile_xy(lon: float, lat: float, z: int) -> tuple[int, int]:
    n = 2 ** z
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return x, y


def basin_bounds_wgs84(grid: Grid) -> tuple[float, float, float, float]:
    from rasterio.warp import transform_bounds

    return transform_bounds(grid.crs, "EPSG:4326", *grid.bounds)


def fetch_basemap(grid: Grid, z: int, out: Path, log=print) -> None:
    """Download the Esri World Imagery XYZ tiles covering the grid and save one Web Mercator GeoTIFF."""
    import requests
    from PIL import Image
    from rasterio.transform import from_origin

    w, s, e, n = basin_bounds_wgs84(grid)
    x0, y0 = _tile_xy(w, n, z)
    x1, y1 = _tile_xy(e, s, z)
    nx, ny = x1 - x0 + 1, y1 - y0 + 1
    img = np.zeros((ny * 256, nx * 256, 3), np.uint8)
    sess = requests.Session()
    sess.headers["User-Agent"] = "thai-crop-model research figure (CMCC)"
    for ty in range(y0, y1 + 1):
        for tx in range(x0, x1 + 1):
            for k in range(4):
                try:
                    r = sess.get(ESRI.format(z=z, y=ty, x=tx), timeout=30)
                    r.raise_for_status()
                    tile = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
                    break
                except Exception:
                    if k == 3:
                        raise
                    time.sleep(2 * (k + 1))
            img[(ty - y0) * 256:(ty - y0 + 1) * 256, (tx - x0) * 256:(tx - x0 + 1) * 256] = tile
            time.sleep(0.05)                                   # polite rate
    res = 2 * math.pi * R / (256 * 2 ** z)
    left, top = -math.pi * R + x0 * 256 * res, math.pi * R - y0 * 256 * res
    prof = {"driver": "GTiff", "height": img.shape[0], "width": img.shape[1], "count": 3, "dtype": "uint8",
            "crs": "EPSG:3857", "transform": from_origin(left, top, res, res), "compress": "deflate"}
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out, "w", **prof) as dst:
        dst.write(img.transpose(2, 0, 1))
    log(f"basemap: {nx} x {ny} tiles (zoom {z}) -> {out} ({img.shape[1]} x {img.shape[0]} px)")


def _to_mercator(arr: np.ndarray, src_tr, src_crs, dst_tr, dst_shape, nodata: int = 0) -> np.ndarray:
    from rasterio.enums import Resampling
    from rasterio.warp import reproject

    out = np.full(dst_shape, nodata, arr.dtype)
    reproject(arr, out, src_transform=src_tr, src_crs=src_crs, dst_transform=dst_tr, dst_crs="EPSG:3857",
              src_nodata=nodata, dst_nodata=nodata, resampling=Resampling.nearest)
    return out


def figures(args, cfg, log=print) -> None:
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from rasterio.enums import Resampling
    from rasterio.transform import Affine

    grid = Grid.load(resolve("data/interim/grid.json"))
    tab = class_tables(cfg["labels"])
    colors = {c["code"]: c["color"] for c in cfg["labels"]["classes"]}
    codes = [int(c) for c in tab.code]
    lut = np.zeros((256, 4), np.uint8)                       # 8-bit RGBA lookup (memory: 4 bytes / pixel)
    for c in codes:
        lut[c] = np.round(255 * np.array(matplotlib.colors.to_rgba(colors[c], alpha=args.alpha)))
    bm_p = resolve(f"outputs/basin/basemap_esri_z{ZOOM}.tif")
    if args.no_basemap or not bm_p.exists():
        if not args.no_basemap:
            sys.exit(f"{bm_p} missing - run with --fetch-basemap first (s_download queue)")
        from rasterio.warp import calculate_default_transform
        dt, dw, dh = calculate_default_transform(grid.crs, "EPSG:3857", grid.width // STEP, grid.height // STEP,
                                                 *grid.bounds)
        base, bm_tr = np.full((dh, dw, 3), 200, np.uint8), dt
    else:
        with rasterio.open(bm_p) as src:
            base, bm_tr = src.read().transpose(1, 2, 0), src.transform
    shape = base.shape[:2]
    ext = (bm_tr.c, bm_tr.c + shape[1] * bm_tr.a, bm_tr.f + shape[0] * bm_tr.e, bm_tr.f)
    H, W = -(-grid.height // STEP), -(-grid.width // STEP)
    src_tr = grid.transform * Affine.scale(STEP)
    inside = np.load(resolve(f"outputs/basin/aoi_mask_s{STEP}.npy"))[:H, :W]
    inside_m = _to_mercator(inside.astype(np.uint8), src_tr, grid.crs, bm_tr, shape) > 0
    # crop the figure to the basin (+ 3 % margin)
    rr, cc = np.where(inside_m)
    m = int(0.03 * max(np.ptp(rr), np.ptp(cc)))
    r0, r1, c0, c1 = max(0, rr.min() - m), min(shape[0], rr.max() + m), max(0, cc.min() - m), min(shape[1], cc.max() + m)

    def read_dec(path: Path) -> np.ndarray:
        with rasterio.open(path) as src:
            return src.read(1, out_shape=(H, W), resampling=Resampling.nearest)

    out_dir = ensure_dir("outputs/figures/maps/basin")
    root = resolve("outputs/basin")
    insts = args.instances or sorted(p.name for p in root.iterdir() if (p / "tiles").is_dir())
    for iid in insts:
        layers = [("Satellite (Esri World Imagery)", None)]
        ref = read_dec(resolve(f"data/interim/harmonized_labels/{iid}/labels.tif"))
        layers.append(("Reference labels", np.where(np.isin(ref, codes) & inside, ref, 0).astype(np.uint8)))
        missing = []
        for k, name in MODELS:
            p = root / iid / f"{k}.tif"
            if p.exists():
                layers.append((name, np.where(inside, read_dec(p), 0).astype(np.uint8)))
            else:
                missing.append(name)
                layers.append((name, None))
        if missing and not args.allow_missing:
            log(f"{iid}: mosaics missing for {missing} - skipped (use --allow-missing for a partial figure)")
            continue
        ph = 5.2
        pw = ph * (c1 - c0) / (r1 - r0)
        fh = 2 * ph + 2.0
        fig, axs = plt.subplots(2, 4, figsize=(4 * pw + 0.4, fh))
        fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.85 / fh, bottom=1.15 / fh, wspace=0.03, hspace=0.09)
        for ax, (name, arr) in zip(axs.ravel(), layers):
            ax.imshow(base[r0:r1, c0:c1], interpolation="bilinear")
            if arr is not None:
                rgba = lut[_to_mercator(arr, src_tr, grid.crs, bm_tr, shape)[r0:r1, c0:c1]]
                ax.imshow(rgba, interpolation="nearest")
                del rgba
            elif name != layers[0][0]:
                ax.text(0.5, 0.5, "mosaic not ready", ha="center", va="center", transform=ax.transAxes, color="w")
            ax.contour(inside_m[r0:r1, c0:c1], levels=[0.5], colors="#facc15", linewidths=0.8)
            ax.set_title(name, fontsize=9, fontweight="bold")
            ax.set_xticks([]), ax.set_yticks([])
        # scale bar (Web Mercator is stretched by 1/cos(lat))
        lat = math.degrees(math.atan(math.sinh((bm_tr.f + (r0 + r1) / 2 * bm_tr.e) / R)))
        px = 20000 / (bm_tr.a * math.cos(math.radians(lat)))       # 20 km in pixels
        a0 = axs[0, 0]
        y = (r1 - r0) * 0.96
        a0.plot([(c1 - c0) * 0.06, (c1 - c0) * 0.06 + px], [y, y], color="white", lw=3, solid_capstyle="butt")
        a0.text((c1 - c0) * 0.06 + px / 2, y - (r1 - r0) * 0.012, "20 km", color="white", ha="center", va="bottom",
                fontsize=8, fontweight="bold")
        legend = [Patch(fc=colors[c], ec="black", lw=0.3, label=n) for c, n in zip(codes, tab.name)] + \
                 [Patch(fc="none", ec="#facc15", lw=1.2, label="Basin outline")]
        fig.legend(handles=legend, loc="lower center", ncol=len(legend), fontsize=8, frameon=False,
                   bbox_to_anchor=(0.5, 0.045), handlelength=1.4, columnspacing=1.2)
        fig.text(0.5, 0.012, f"Whole-basin maps at 80 m display resolution (10 m GeoTIFFs in outputs/basin/{iid}/); "
                 f"Experiment A models, full season, all 6 bands.\nReference = harmonised 7-class labels "
                 f"(unlabelled = transparent). {ATTRIBUTION}.", ha="center", va="bottom", fontsize=6.5, color="#444",
                 linespacing=1.4)
        fig.suptitle(f"{iid.replace('_', ' ')} - reference and model predictions over the whole basin", fontsize=12,
                     y=1 - 0.25 / fh)
        stem = out_dir / f"basin_{iid}{'_preview' if args.no_basemap else ''}"
        fig.savefig(f"{stem}.png", dpi=args.dpi)
        if not args.no_basemap:
            fig.savefig(f"{stem}.pdf", dpi=args.dpi)
        plt.close(fig)
        del layers, ref
        log(f"{iid}: {stem}.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", nargs="+")
    ap.add_argument("--fetch-basemap", action="store_true", help="download the basemap (needs internet: s_download)")
    ap.add_argument("--no-basemap", action="store_true", help="grey background (layout preview)")
    ap.add_argument("--allow-missing", action="store_true", help="draw instances with unfinished mosaics")
    ap.add_argument("--alpha", type=float, default=0.85, help="map opacity over the basemap")
    ap.add_argument("--dpi", type=int, default=250)
    args = ap.parse_args()
    cfg = load_config()
    if args.fetch_basemap:
        grid = Grid.load(resolve("data/interim/grid.json"))
        p = resolve(f"outputs/basin/basemap_esri_z{ZOOM}.tif")
        if not p.exists():
            fetch_basemap(grid, ZOOM, p)
    figures(args, cfg)


if __name__ == "__main__":
    main()
