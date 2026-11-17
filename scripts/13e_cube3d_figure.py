#!/usr/bin/env python
"""Static Lexcube-style 3D data-cube figure (PNG) of the weekly time series at the Suphanburi site.

    python scripts/13e_cube3d_figure.py                          # wet_2023, NDVI | NDWI | VH, full 10 m
    python scripts/13e_cube3d_figure.py --instance cool_2023 --step 3 --bands NDVI VV

Cube = x (15 km) x y (15 km) x time (weekly composites of the season). As in Lexcube: the front face is the map of
the first week, the top face the slice along the northern edge through all weeks, the right face the slice along
the eastern edge through all weeks (time runs back into the cube). Values are the model inputs in physical units
(indices; S1 in dB): gaps linearly filled and zero-phase Butterworth smoothed along time
(src/features/patches.py fill_and_smooth, configs/preprocessing.yaml smoothing). Rendered with matplotlib affine
image transforms (no browser needed). Output: outputs/figures/cubes/cube3d_<instance>_Suphanburi.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
import zarr

from src.common.config import ensure_dir, load_config, resolve
from src.features.patches import fill_and_smooth, to_physical

FONT, INK, INK2, MM = "Nimbus Sans", "#1a1a1a", "#555555", 1 / 25.4
SITE = "site_Suphanburi"
STYLE = {"NDVI": ("YlGn", 0.0, 0.9, "NDVI"), "EVI": ("YlGn", 0.0, 0.8, "EVI"), "SAVI": ("YlGn", 0.0, 0.7, "SAVI"),
         "NDWI": ("BrBG", -0.4, 0.4, "NDWI"), "VV": ("cividis", -18, -4, "VV (dB)"), "VH": ("cividis", -26, -12, "VH (dB)")}


def draw_cube(ax, cube: np.ndarray, cmap, vmin, vmax, dates, depth_frac=0.55, angle=32):
    """cube (T, H, W) -> Lexcube-style oblique cube on ax (front = week 1, time runs back)."""
    T, H, W = cube.shape
    D = depth_frac * W
    ax_t, ay_t = D * np.cos(np.radians(angle)) / T, D * np.sin(np.radians(angle)) / T
    kw = dict(cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest", aspect="auto")
    # top face: row 0 (northern edge) through time, (x, t) -> (x + ax*t, H + ay*t)
    top = cube[:, 0, :]                                             # (T, W)
    im = ax.imshow(top, origin="lower", extent=(0, W, 0, T), **kw)
    im.set_transform(mtransforms.Affine2D(np.array([[1, ax_t, 0], [0, ay_t, H], [0, 0, 1]])) + ax.transData)
    # right face: column W-1 (eastern edge) through time, (t, y) -> (W + ax*t, y + ay*t)
    right = cube[:, ::-1, -1].T                                     # (H, T), row 0 = southern edge
    im = ax.imshow(right, origin="lower", extent=(0, T, 0, H), **kw)
    im.set_transform(mtransforms.Affine2D(np.array([[ax_t, 0, W], [ay_t, 1, 0], [0, 0, 1]])) + ax.transData)
    # front face: map of the first week
    front = ax.imshow(cube[0], origin="upper", extent=(0, W, 0, H), **kw)
    # cube edges
    ex, ey = ax_t * T, ay_t * T
    for (x0, y0), (x1, y1) in [((0, 0), (W, 0)), ((W, 0), (W, H)), ((W, H), (0, H)), ((0, H), (0, 0)),
                               ((0, H), (ex, H + ey)), ((W, H), (W + ex, H + ey)), ((W, 0), (W + ex, ey)),
                               ((ex, H + ey), (W + ex, H + ey)), ((W + ex, H + ey), (W + ex, ey))]:
        ax.plot([x0, x1], [y0, y1], color="#222222", lw=0.6)
    # time ticks along the lower-right depth edge
    for t in (0, T // 2, T - 1):
        x, y = W + ax_t * (t + 0.5), ay_t * (t + 0.5)
        ax.plot([x, x + 0.012 * W], [y, y - 0.02 * W], color="#222222", lw=0.5)
        ax.text(x + 0.02 * W, y - 0.035 * W, dates[t], fontsize=5.5, color=INK2, ha="left", va="top")
    ax.text(ex * 0.5 - 0.04 * W, H + ey * 0.5 + 0.05 * W, "time (weekly) \u2192", fontsize=6, color=INK2,
            rotation=angle, ha="center", va="center")
    ax.set_xlim(-0.03 * W, W + ex + 0.25 * W)
    ax.set_ylim(-0.22 * W, H + ey + 0.03 * W)
    ax.set_aspect("equal")
    ax.axis("off")
    return front


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="wet_2023")
    ap.add_argument("--bands", nargs="+", default=["NDVI", "NDWI", "VH"])
    ap.add_argument("--step", type=int, default=1, help="spatial subsampling (1 = full 10 m)")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()
    cfg = load_config()
    site = next(s for s in cfg["experiments"]["inference"]["sites"] if s["name"] == SITE)
    bpx = int(cfg["experiments"]["spatial_split"]["block_size_m"] / cfg["project"]["grid"]["resolution"])
    r0, c0, size = site["block_row0"] * bpx, site["block_col0"] * bpx, site["size_blocks"] * bpx
    g = zarr.open_group(str(resolve(f"data/processed/cubes/{args.instance}.zarr")), "r")
    names = list(g.attrs["bands"])
    bi = [names.index(b) for b in args.bands]
    raw = np.asarray(g["data"][:, bi, r0:r0 + size:args.step, c0:c0 + size:args.step])     # (T, B, H, W) int16
    # gap filling + smoothing in strips of rows (memory: the full 10 m window at once needs > 6 GB of temporaries)
    sm = np.empty(raw.shape, np.float32)                                                       # (T, B, H, W)
    for a in range(0, raw.shape[2], 100):
        phys = to_physical(raw[None, :, :, a:a + 100], bi)                                     # (1, T, B, h, W)
        sm[:, :, a:a + 100] = fill_and_smooth(phys, cfg["preprocessing"]["smoothing"])[0]
    del raw
    start = pd.Timestamp(g.attrs["season_start"])
    dates = [(start + pd.Timedelta(days=int(d) + 3)).strftime("%d %b") for d in g.attrs["week_offset_days"]]

    plt.rcParams.update({"font.family": FONT, "font.size": 6.5, "pdf.fonttype": 42})
    n = len(args.bands)
    fig, axs = plt.subplots(1, n, figsize=(62 * n * MM, 72 * MM), squeeze=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.12, wspace=0.05)
    for ax, b, k in zip(axs[0], args.bands, range(n)):
        cmap, vmin, vmax, lab = STYLE[b]
        front = draw_cube(ax, sm[:, k], cmap, vmin, vmax, dates)
        ax.set_title(lab, fontsize=8, fontweight="bold", pad=1)
        cb = fig.colorbar(front, ax=ax, orientation="horizontal", fraction=0.045, pad=0.0, aspect=30, shrink=0.7)
        cb.ax.tick_params(labelsize=5.5, length=1.5, width=0.4)
        cb.outline.set_linewidth(0.4)
    T = sm.shape[0]
    fig.suptitle(f"{args.instance.replace('_', ' ')} - Suphanburi site (15 x 15 km, {10 * args.step} m): weekly "
                 f"data cube, {T} weeks ({dates[0]} - {dates[-1]})", fontsize=9)
    fig.text(0.5, 0.02, "front = first week; top / right faces = northern / eastern edge through all weeks. "
             "Gap-filled and zero-phase smoothed model inputs (S1 in dB).", ha="center", fontsize=5.8, color=INK2)
    out = ensure_dir("outputs/figures/cubes") / f"cube3d_{args.instance}_Suphanburi{'' if args.step == 1 else f'_s{args.step}'}.png"
    fig.savefig(out, dpi=args.dpi)
    print(out)


if __name__ == "__main__":
    main()
