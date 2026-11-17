#!/usr/bin/env python
"""Stage 13d - whole-basin 2D CNN vs 3D CNN + DoY map with a zoom on the Suphanburi site, on satellite imagery.

    python scripts/13d_basin_zoom_2d_3d.py --fetch-basemap --instances wet_2023   # zoom basemap once (s_download)
    python scripts/13d_basin_zoom_2d_3d.py --instances wet_2023
    python scripts/13d_basin_zoom_2d_3d.py --no-basemap --instances wet_2023     # layout preview (offline)

One figure per season instance, 1 x 4 panels: basin 2D CNN | basin 3D CNN + DoY (80 m, zoom-11 Esri basemap of
stage 13c, white box = zoom window) | Suphanburi site 2D CNN | 3D CNN + DoY (10 m, zoom-15 Esri basemap). Maps from
the stage 12c mosaics (Experiment A, full season, all 6 bands), clipped to the basin. The held-out site scores of
both models go to the caption file, not on the maps.
Outputs: outputs/figures/maps/basin/basin_2d_vs_3ddoy_<instance>.{png,pdf}, _caption.txt
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rasterio
import numpy as np

from src.common.config import ensure_dir, load_config, resolve
from src.common.grid import Grid
from src.labels.harmonize_classes import class_tables

MODELS = [("cnn2d", "2D CNN"), ("cnn3d_doy", "3D CNN + DoY")]
SITE = "site_Suphanburi"
ZOOM_HI = 15


def _s13c():
    spec = importlib.util.spec_from_file_location("s13c", Path(__file__).parent / "13c_basin_comparison.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def site_window(cfg, grid: Grid) -> tuple[int, int, int]:
    site = next(s for s in cfg["experiments"]["inference"]["sites"] if s["name"] == SITE)
    bpx = int(cfg["experiments"]["spatial_split"]["block_size_m"] / grid.res)
    return site["block_row0"] * bpx, site["block_col0"] * bpx, site["size_blocks"] * bpx


def fetch_xyz(bounds_wgs84, z: int, out: Path, log=print) -> None:
    """Esri World Imagery XYZ tiles covering bounds (w, s, e, n) -> one Web Mercator GeoTIFF."""
    import io
    import time

    import requests
    from PIL import Image
    from rasterio.transform import from_origin

    s13c = _s13c()
    w, s, e, n = bounds_wgs84
    x0, y0 = s13c._tile_xy(w, n, z)
    x1, y1 = s13c._tile_xy(e, s, z)
    img = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256, 3), np.uint8)
    sess = requests.Session()
    sess.headers["User-Agent"] = "thai-crop-model research figure (CMCC)"
    for ty in range(y0, y1 + 1):
        for tx in range(x0, x1 + 1):
            for k in range(4):
                try:
                    r = sess.get(s13c.ESRI.format(z=z, y=ty, x=tx), timeout=30)
                    r.raise_for_status()
                    tile = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
                    break
                except Exception:
                    if k == 3:
                        raise
                    time.sleep(2 * (k + 1))
            img[(ty - y0) * 256:(ty - y0 + 1) * 256, (tx - x0) * 256:(tx - x0 + 1) * 256] = tile
            time.sleep(0.05)
    res = 2 * math.pi * s13c.R / (256 * 2 ** z)
    left, top = -math.pi * s13c.R + x0 * 256 * res, math.pi * s13c.R - y0 * 256 * res
    prof = {"driver": "GTiff", "height": img.shape[0], "width": img.shape[1], "count": 3, "dtype": "uint8",
            "crs": "EPSG:3857", "transform": from_origin(left, top, res, res), "compress": "deflate"}
    with rasterio.open(out, "w", **prof) as dst:
        dst.write(img.transpose(2, 0, 1))
    log(f"zoom basemap: {(x1 - x0 + 1) * (y1 - y0 + 1)} tiles (zoom {z}) -> {out}")


def main() -> None:
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.patches import ConnectionPatch, Patch, Rectangle
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.warp import transform_bounds
    from rasterio.windows import Window

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", nargs="+", default=["cool_2023", "hot_2023", "wet_2023"])
    ap.add_argument("--fetch-basemap", action="store_true")
    ap.add_argument("--no-basemap", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.85)
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()
    cfg = load_config()
    s13c = _s13c()
    grid = Grid.load(resolve("data/interim/grid.json"))
    tab = class_tables(cfg["labels"])
    colors = {c["code"]: c["color"] for c in cfg["labels"]["classes"]}
    codes = [int(c) for c in tab.code]
    lut = np.zeros((256, 4), np.uint8)
    for c in codes:
        lut[c] = np.round(255 * np.array(matplotlib.colors.to_rgba(colors[c], alpha=args.alpha)))
    r0, c0, size = site_window(cfg, grid)
    site_tr = grid.transform * Affine.translation(c0, r0)
    site_bounds = (site_tr.c, site_tr.f - size * grid.res, site_tr.c + size * grid.res, site_tr.f)
    hi_p = resolve(f"outputs/basin/basemap_esri_z{ZOOM_HI}_suphanburi.tif")
    if args.fetch_basemap and not hi_p.exists():
        fetch_xyz(transform_bounds(grid.crs, "EPSG:4326", *site_bounds), ZOOM_HI, hi_p)

    # ---- basemaps ------------------------------------------------------------------------------------------------
    lo_p = resolve(f"outputs/basin/basemap_esri_z{s13c.ZOOM}.tif")
    if args.no_basemap:
        from rasterio.warp import calculate_default_transform
        dt, dw, dh = calculate_default_transform(grid.crs, "EPSG:3857", grid.width // s13c.STEP,
                                                 grid.height // s13c.STEP, *grid.bounds)
        lo, lo_tr = np.full((dh, dw, 3), 200, np.uint8), dt
        dt, dw, dh = calculate_default_transform(grid.crs, "EPSG:3857", size, size, *site_bounds)
        hi, hi_tr = np.full((dh, dw, 3), 200, np.uint8), dt
    else:
        for p in (lo_p, hi_p):
            if not p.exists():
                sys.exit(f"{p} missing - run with --fetch-basemap on s_download")
        with rasterio.open(lo_p) as src:
            lo, lo_tr = src.read().transpose(1, 2, 0), src.transform
        with rasterio.open(hi_p) as src:
            hi, hi_tr = src.read().transpose(1, 2, 0), src.transform
    # basin crop (as stage 13c)
    STEP = s13c.STEP
    H, W = -(-grid.height // STEP), -(-grid.width // STEP)
    src_lo = grid.transform * Affine.scale(STEP)
    inside = np.load(resolve(f"outputs/basin/aoi_mask_s{STEP}.npy"))[:H, :W]
    inside_m = s13c._to_mercator(inside.astype(np.uint8), src_lo, grid.crs, lo_tr, lo.shape[:2]) > 0
    rr, cc = np.where(inside_m)
    m = int(0.03 * max(np.ptp(rr), np.ptp(cc)))
    br0, br1 = max(0, rr.min() - m), min(lo.shape[0], rr.max() + m)
    bc0, bc1 = max(0, cc.min() - m), min(lo.shape[1], cc.max() + m)
    # zoom window: site bounds in Web Mercator -> pixel rows / cols of both basemaps
    from rasterio.warp import transform as wtransform
    xs, ys = wtransform(grid.crs, "EPSG:3857", [site_bounds[0], site_bounds[2]], [site_bounds[1], site_bounds[3]])
    to_px = lambda tr, x, y: ((x - tr.c) / tr.a, (y - tr.f) / tr.e)            # -> (col, row)
    zc0, zr1 = to_px(hi_tr, xs[0], ys[0])
    zc1, zr0 = to_px(hi_tr, xs[1], ys[1])
    zr0, zr1, zc0, zc1 = int(max(0, zr0)), int(min(hi.shape[0], zr1)), int(max(0, zc0)), int(min(hi.shape[1], zc1))
    bx0, by1 = to_px(lo_tr, xs[0], ys[0])
    bx1, by0 = to_px(lo_tr, xs[1], ys[1])
    box = (bx0 - bc0, by0 - br0, bx1 - bx0, by1 - by0)                     # in the cropped basin panel
    # basin mask of the zoom window from the 1/8 mask (nearest upsampling, exact enough at 10 m for a site window)
    inside_hi = np.repeat(np.repeat(inside, STEP, 0), STEP, 1)[r0:r0 + size, c0:c0 + size]

    out_dir = ensure_dir("outputs/figures/maps/basin")
    root = resolve("outputs/basin")
    for iid in args.instances:
        maps_lo, maps_hi, scores = {}, {}, {}
        for k, _ in MODELS:
            p = root / iid / f"{k}.tif"
            if not p.exists():
                sys.exit(f"{p} missing")
            with rasterio.open(p) as src:
                maps_lo[k] = np.where(inside, src.read(1, out_shape=(H, W), resampling=Resampling.nearest), 0)
                maps_hi[k] = np.where(inside_hi, src.read(1, window=Window(c0, r0, size, size)), 0).astype(np.uint8)
            sj = resolve(f"outputs/predictions/{iid}/{SITE}/{k}.json")
            if sj.exists():
                h = json.loads(sj.read_text()).get("metrics_heldout") or {}
                scores[k] = (h.get("overall_accuracy"), h.get("macro_f1"), h.get("n"))
        bh = 6.0
        bw = bh * (bc1 - bc0) / (br1 - br0)
        zw = bh * (zc1 - zc0) / (zr1 - zr0)
        fig = plt.figure(figsize=(2 * bw + 2 * zw + 0.6, bh + 1.5))
        gs = fig.add_gridspec(1, 4, width_ratios=[bw, bw, zw, zw], wspace=0.04, left=0.01, right=0.99,
                              top=1 - 0.55 / (bh + 1.5), bottom=1.0 / (bh + 1.5))
        axs = [fig.add_subplot(gs[0, i]) for i in range(4)]
        for j, (k, name) in enumerate(MODELS):
            a = axs[j]
            a.imshow(lo[br0:br1, bc0:bc1], interpolation="bilinear")
            a.imshow(lut[s13c._to_mercator(maps_lo[k].astype(np.uint8), src_lo, grid.crs, lo_tr, lo.shape[:2])
                         [br0:br1, bc0:bc1]], interpolation="nearest")
            a.contour(inside_m[br0:br1, bc0:bc1], levels=[0.5], colors="#facc15", linewidths=0.8)
            a.add_patch(Rectangle(box[:2], box[2], box[3], fill=False, ec="white", lw=1.4))
            a.set_title(f"{name} - whole basin", fontsize=9, fontweight="bold")
            z = axs[2 + j]
            z.imshow(hi[zr0:zr1, zc0:zc1], interpolation="bilinear")
            z.imshow(lut[s13c._to_mercator(maps_hi[k], site_tr, grid.crs, hi_tr, hi.shape[:2])[zr0:zr1, zc0:zc1]],
                     interpolation="nearest")
            z.set_title(f"{name} - Suphanburi (15 km)", fontsize=9, fontweight="bold")
            for s in z.spines.values():
                s.set_edgecolor("#333333"), s.set_linewidth(1.0)
        for a in axs:
            a.set_xticks([]), a.set_yticks([])
        # connectors from the box in the 3D+DoY basin panel to the first zoom panel
        for (xa, ya), (xb, yb) in (((box[0] + box[2], box[1]), (0, 0)),
                                   ((box[0] + box[2], box[1] + box[3]), (0, zr1 - zr0))):
            fig.add_artist(ConnectionPatch((xa, ya), (xb, yb), "data", "data", axesA=axs[1], axesB=axs[2],
                                           color="white", lw=0.9, ls="--"))
        # scale bars
        R = s13c.R
        for a, tr, rr_, cc_, km in ((axs[0], lo_tr, (br0, br1), (bc0, bc1), 20), (axs[2], hi_tr, (zr0, zr1), (zc0, zc1), 2)):
            lat = math.degrees(math.atan(math.sinh((tr.f + (rr_[0] + rr_[1]) / 2 * tr.e) / R)))
            px = km * 1000 / (tr.a * math.cos(math.radians(lat)))
            hgt, wid = rr_[1] - rr_[0], cc_[1] - cc_[0]
            a.plot([wid * 0.06, wid * 0.06 + px], [hgt * 0.95] * 2, color="white", lw=3, solid_capstyle="butt")
            a.text(wid * 0.06 + px / 2, hgt * 0.935, f"{km} km", color="white", ha="center", va="bottom", fontsize=8,
                   fontweight="bold")
        legend = [Patch(fc=colors[c], ec="black", lw=0.3, label=n) for c, n in zip(codes, tab.name)] + \
                 [Patch(fc="none", ec="#facc15", lw=1.2, label="Basin outline"),
                  Patch(fc="white", ec="#333333", lw=1.0, label="Zoom window (white box)")]
        leg = fig.legend(handles=legend, loc="lower center", ncol=len(legend), fontsize=8, frameon=True,
                         bbox_to_anchor=(0.5, 0.06), handlelength=1.4, columnspacing=1.2)
        leg.get_frame().set_edgecolor("none")
        fig.text(0.5, 0.015, "Experiment A models, full season, all 6 bands; basin at 80 m display resolution, zoom at the "
                 f"full 10 m. {s13c.ATTRIBUTION}.", ha="center", fontsize=6.5, color="#444")
        fig.suptitle(f"{iid.replace('_', ' ')} - 2D CNN vs 3D CNN + DoY over the basin, zoom on Suphanburi",
                     fontsize=12, y=1 - 0.2 / (bh + 1.5))
        stem = out_dir / f"basin_2d_vs_3ddoy_{iid}{'_preview' if args.no_basemap else ''}"
        fig.savefig(f"{stem}.png", dpi=args.dpi)
        if not args.no_basemap:
            fig.savefig(f"{stem}.pdf", dpi=args.dpi)
        plt.close(fig)
        cap = [f"{iid}: whole-basin maps (left) and the Suphanburi inference site, 15 x 15 km (right), of the 2D CNN and "
               f"the 3D CNN + DoY on Esri World Imagery. Held-out (val + test) scores at the Suphanburi site:"]
        for k, name in MODELS:
            if k in scores:
                oa, f1, n = scores[k]
                cap.append(f"  {name}: OA {100 * oa:.1f} %, macro-F1 {f1:.3f} (n = {n:,} pixels)")
        (out_dir / f"basin_2d_vs_3ddoy_{iid}_caption.txt").write_text("\n".join(cap) + "\n")
        print(f"{iid}: {stem}.png")


if __name__ == "__main__":
    main()
