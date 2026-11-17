#!/usr/bin/env python
"""Publication figure: study-area location map - (a) Esri 10 m land cover 2023 clipped to the study area on Esri
World Imagery, (b) Sentinel-2 MGRS tiles and Sentinel-1 acquisition footprints over the study area on OpenStreetMap.

    python scripts/03d_location_map.py                    # both basemaps already cached for the basin figures

Both panels show the basin extent of the cached basemaps (outputs/basin/basemap_esri_z11.tif from
scripts/13c_basin_comparison.py, outputs/basin/basemap_osm_z11.tif from scripts/03b_harmonization_figures.py);
no download needed.
(a) Esri / Impact Observatory 10 m land cover (data/raw/esri_landcover/esri_lulc_<year>.tif) inside the working AOI
    (data/interim/aoi.gpkg, the surveyed region), Esri class colours, class area shares (10 m) in the legend.
(b) The Sentinel-2 MGRS tiles (data/interim/catalogue/s2_scenes.parquet, exact UTM tile extents) and the recurring
    Sentinel-1 footprints (s1_scenes.parquet: bounding boxes of the preprocessed GRD slices, grouped at 0.1 deg;
    positions used >= --min-s1-count times) that intersect the study area, ascending solid, descending dashed;
    outlines are clipped at the map edge.
--fetch-basemap (optional, s_download queue) downloads larger Esri extents for a wider panel (b) / inset; unused.
Outputs: outputs/figures/maps/location/location_map.{png,pdf}, _caption.txt
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.warp import reproject, transform_bounds
from shapely.geometry import box

from src.common.config import ensure_dir, load_config, resolve

FONT, INK, INK2, MM = "Nimbus Sans", "#1a1a1a", "#555555", 1 / 25.4
R = 6378137.0
ATTRIBUTION = "Imagery: Esri World Imagery (Esri, Maxar, Earthstar Geographics, GIS User Community)"
# Esri / Impact Observatory 10 m LULC: official class colours
ESRI_CLASSES = {1: ("Water", "#419BDF"), 2: ("Trees", "#397D49"), 4: ("Flooded vegetation", "#7A87C6"),
                5: ("Crops", "#E49635"), 7: ("Built area", "#C4281B"), 8: ("Bare ground", "#A59B8F"),
                9: ("Snow/ice", "#A8EBFF"), 10: ("Clouds", "#616161"), 11: ("Rangeland", "#E3E2C3")}
C_S2, C_S1, C_AOI = "#2a78d6", "#eb6834", "#FFFFFF"     # S2 blue / S1 orange (validated pair) on the light OSM map
B_ZOOM, I_ZOOM, I_BOUNDS = 10, 5, (92.0, 5.0, 110.0, 24.0)  # panel b zoom, inset zoom + extent (lon/lat)


def _p13c():
    spec = importlib.util.spec_from_file_location("p13c", resolve("scripts/13c_basin_comparison.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Bounds:            # duck-types the Grid that 13c's fetch_basemap expects (.crs, .bounds)
    def __init__(self, w, s, e, n):
        self.crs, self.bounds = "EPSG:4326", (w, s, e, n)


def merc(lon, lat):
    return R * np.radians(lon), R * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def s2_bounds_wgs84(pad_deg: float = 0.25) -> tuple:
    """Panel-b extent (lon/lat) from the S2 tile extents - no geopandas, so --fetch-basemap never loads a second
    GDAL build next to rasterio (pyogrio + rasterio in one process crashed the GeoTIFF write, job 287483)."""
    from pyproj import Transformer

    d = pd.read_parquet(resolve("data/interim/catalogue/s2_scenes.parquet"))
    t = Transformer.from_crs("EPSG:32647", "EPSG:4326", always_xy=True)
    lon0, lat0 = t.transform(d.tx0.min(), d.ty0.min())
    lon1, lat1 = t.transform(d.tx1.max(), d.ty1.max())
    lon2, _ = t.transform(d.tx0.min(), d.ty1.max())
    lon3, _ = t.transform(d.tx1.max(), d.ty0.min())
    return min(lon0, lon2) - pad_deg, lat0 - pad_deg, max(lon1, lon3) + pad_deg, lat1 + pad_deg


def s2_tiles():
    import geopandas as gpd

    d = pd.read_parquet(resolve("data/interim/catalogue/s2_scenes.parquet"))
    t = d.groupby("tile")[["tx0", "ty0", "tx1", "ty1"]].first()
    return gpd.GeoDataFrame({"tile": t.index}, geometry=[box(*r) for r in t.itertuples(index=False)],
                            crs="EPSG:32647").to_crs("EPSG:3857")


def s1_frames(min_count: int):
    import geopandas as gpd

    d = pd.read_parquet(resolve("data/interim/catalogue/s1_scenes.parquet"))
    g = d.assign(**{k: d[k].round(1) for k in "wsen"}).groupby(["pass", "w", "s", "e", "n"]).size().reset_index(name="count")
    g = g[g["count"] >= min_count]
    return gpd.GeoDataFrame(g, geometry=[box(r.w, r.s, r.e, r.n) for r in g.itertuples()], crs="EPSG:4326").to_crs("EPSG:3857")


def read_img(p: Path):
    with rasterio.open(p) as src:
        b = src.bounds
        return src.read().transpose(1, 2, 0), (b.left, b.right, b.bottom, b.top)


def lonlat_ticks(ax, step: float):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    lon0, lat0, lon1, lat1 = transform_bounds("EPSG:3857", "EPSG:4326", x0, y0, x1, y1)
    lons = np.arange(math.ceil(lon0 / step) * step, lon1 + 1e-9, step)
    lats = np.arange(math.ceil(lat0 / step) * step, lat1 + 1e-9, step)
    ax.set_xticks(merc(lons, 0 * lons)[0], [f"{v:g}°E" for v in lons])
    ax.set_yticks(merc(0 * lats, lats)[1], [f"{v:g}°N" for v in lats])
    ax.tick_params(labelsize=5.5, length=2, width=0.4, colors=INK2)
    for lab in ax.get_yticklabels():
        lab.set_rotation(90), lab.set_va("center")


def scalebar(ax, km: float, loc=(0.05, 0.04), color="white"):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    lat = math.degrees(2 * math.atan(math.exp((y0 + y1) / 2 / R)) - math.pi / 2)
    L = km * 1000 / math.cos(math.radians(lat))           # Web Mercator length of km at the map centre
    xs, ys = x0 + loc[0] * (x1 - x0), y0 + loc[1] * (y1 - y0)
    h = 0.012 * (y1 - y0)
    for k in range(2):
        ax.add_patch(Rectangle((xs + k * L / 2, ys), L / 2, h, fc="white" if k % 2 else "black", ec="black", lw=0.4,
                               zorder=8))
    for f, lab in ((0, "0"), (0.5, f"{km / 2:g}"), (1, f"{km:g} km")):
        ax.text(xs + f * L, ys + 1.8 * h, lab, ha="center", va="bottom", fontsize=5.5, color=color, zorder=8,
                fontweight="bold")


def north_arrow(ax, loc=(0.93, 0.9), color="white"):
    ax.annotate("N", xy=loc, xytext=(loc[0], loc[1] - 0.08), xycoords="axes fraction", ha="center", va="center",
                fontsize=7, fontweight="bold", color=color,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0), zorder=8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch-basemap", action="store_true", help="download the imagery (internet: s_download queue)")
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--min-s1-count", type=int, default=20, help="S1 footprint positions used at least this often")
    ap.add_argument("--dpi", type=int, default=400)
    args = ap.parse_args()
    p_a = resolve("outputs/basin/basemap_esri_z11.tif")         # cached Esri World Imagery of the basin (13c)
    p_b = resolve("outputs/basin/basemap_osm_z11.tif")          # cached OpenStreetMap of the basin (03b)
    if args.fetch_basemap:                                     # optional larger extents (not used by default)
        bb = s2_bounds_wgs84()
        m = _p13c()
        for p, z, b in ((resolve(f"outputs/basin/basemap_esri_location_z{B_ZOOM}.tif"), B_ZOOM, bb),
                        (resolve(f"outputs/basin/basemap_esri_inset_z{I_ZOOM}.tif"), I_ZOOM, I_BOUNDS)):
            if not p.exists():
                m.fetch_basemap(_Bounds(*b), z, p)
        return
    import geopandas as gpd

    tiles, frames = s2_tiles(), s1_frames(args.min_s1_count)
    for p in (p_a, p_b):
        if not p.exists():
            sys.exit(f"{p} missing (cached by scripts/13c_basin_comparison.py / 03b_harmonization_figures.py)")

    aoi = gpd.read_file(resolve("data/interim/aoi.gpkg"))
    aoi_m = aoi.to_crs("EPSG:3857")
    # ---- land cover, clipped to the AOI, 40 m for display, reprojected onto the panel-a imagery grid ----
    with rasterio.open(resolve(f"data/raw/esri_landcover/esri_lulc_{args.year}.tif")) as src:
        f = 4
        lc = src.read(1, out_shape=(src.height // f, src.width // f), resampling=Resampling.mode)
        tr = src.transform * src.transform.scale(src.width / lc.shape[1], src.height / lc.shape[0])
        inside = ~geometry_mask(aoi.to_crs(src.crs).geometry, lc.shape, tr)
        lc = np.where(inside, lc, 0).astype(np.uint8)
        full = src.read(1)                                          # area shares at 10 m inside the AOI
        fin = ~geometry_mask(aoi.to_crs(src.crs).geometry, full.shape, src.transform)
        vals, cnt = np.unique(full[fin], return_counts=True)
        share = {int(v): c / cnt[vals > 0].sum() for v, c in zip(vals, cnt) if v > 0}
        del full, fin
        lc_crs = src.crs
    img_a, ext_a = read_img(p_a)
    with rasterio.open(p_a) as bm:
        dst_tr, dst_shape = bm.transform, (bm.height, bm.width)
    lc_m = np.zeros(dst_shape, np.uint8)
    reproject(lc, lc_m, src_transform=tr, src_crs=lc_crs, dst_transform=dst_tr, dst_crs="EPSG:3857",
              src_nodata=0, dst_nodata=0, resampling=Resampling.nearest)
    codes = sorted(ESRI_CLASSES)
    lut = np.zeros(256, np.uint8)
    for i, c in enumerate(codes, start=1):
        lut[c] = i
    cmap = ListedColormap(["#00000000"] + [ESRI_CLASSES[c][1] for c in codes])

    plt.rcParams.update({"font.family": FONT, "font.size": 6.5, "pdf.fonttype": 42})
    # layout: two tall maps on top (basin is ~2x taller than wide), legends / regional key underneath
    fig = plt.figure(figsize=(180 * MM, 178 * MM))
    ax_a = fig.add_axes([0.06, 0.25, 0.42, 0.71])
    ax_b = fig.add_axes([0.56, 0.25, 0.42, 0.71])

    # ---- (a) ----
    ax_a.imshow(img_a, extent=ext_a, interpolation="bilinear", zorder=0)
    ax_a.imshow(np.ma.masked_equal(lut[lc_m], 0), extent=ext_a, cmap=cmap, vmin=0, vmax=len(codes),
                interpolation="nearest", zorder=1)
    aoi_m.boundary.plot(ax=ax_a, color=C_AOI, lw=0.9, zorder=3)
    x0, y0, x1, y1 = aoi_m.total_bounds
    pad = 0.03 * (y1 - y0)
    ax_a.set_xlim(max(x0 - pad, ext_a[0]), min(x1 + pad, ext_a[1]))      # never past the imagery (no blank edge)
    ax_a.set_ylim(max(y0 - pad, ext_a[2]), min(y1 + pad, ext_a[3]))
    ax_a.set_aspect("equal")
    lonlat_ticks(ax_a, 0.5)
    scalebar(ax_a, 40)
    north_arrow(ax_a)
    h = [Patch(fc=ESRI_CLASSES[c][1], ec="none", label=f"{ESRI_CLASSES[c][0]} ({100 * share[c]:.1f} %)")
         for c in codes if share.get(c, 0) >= 0.0005]
    h.append(Line2D([], [], color=C_AOI, lw=1.2, label="Study area (13,478 km²)",
                    path_effects=[patheffects.withStroke(linewidth=2.2, foreground="#555555")]))
    ax_a.legend(handles=h, loc="upper left", bbox_to_anchor=(0.0, -0.05), ncol=2, fontsize=6, frameon=False,
                title=f"Esri land cover {args.year} (share of the study area)", title_fontsize=6.5, handlelength=1.2,
                columnspacing=1.2, alignment="left")
    ax_a.set_title("(a) Land use / land cover of the study area", fontsize=8, loc="left", pad=3)
    # ---- (b) same extent as (a), on the cached OpenStreetMap basemap: Sentinel-2 tiles ----
    img_b, ext_b = read_img(p_b)
    ax_b.imshow(img_b, extent=ext_b, interpolation="bilinear", zorder=0)
    ax_b.set_xlim(ax_a.get_xlim()), ax_b.set_ylim(ax_a.get_ylim())
    ax_b.set_aspect("equal")
    xa, xb = ax_b.get_xlim()
    ya, yb = ax_b.get_ylim()
    view = box(xa, ya, xb, yb)
    aoi_u = aoi_m.union_all()
    aoi_m.plot(ax=ax_b, fc="#ffffff59", ec="#222222", lw=0.9, zorder=2)   # hex + alpha (a tuple is read as per-geometry colours)
    tl = tiles[tiles.intersects(aoi_u)]
    tl.boundary.plot(ax=ax_b, color=C_S2, lw=1.3, zorder=4)
    for name, g in zip(tl.tile, tl.geometry):
        vis = g.intersection(view)
        c = vis.centroid if vis.contains(vis.centroid) else vis.representative_point()
        ax_b.text(c.x, c.y, name, ha="center", va="center", fontsize=6.5, color=C_S2, fontweight="bold", zorder=5,
                  bbox=dict(fc=(1, 1, 1, 0.8), ec="none", pad=0.8))
    lonlat_ticks(ax_b, 0.5)
    scalebar(ax_b, 40, color="#1a1a1a")
    north_arrow(ax_b, color="#1a1a1a")
    # ---- regional key under (b): full S2 tiles + full S1 footprints around the study area, plain outlines ----
    fr = frames[frames.intersects(aoi_u)]
    n_asc, n_desc = (fr["pass"] == "ASC").sum(), (fr["pass"] == "DESC").sum()
    ax_k = fig.add_axes([0.56, 0.045, 0.17, 0.17])
    ax_k.set_facecolor("#f4f4f1")
    for ps, g in zip(fr["pass"], fr.geometry):
        ax_k.add_patch(plt.Polygon(np.asarray(g.exterior.coords), fill=False, ec=C_S1, lw=0.9,
                                   ls="-" if ps == "ASC" else (0, (3, 2)), zorder=2))
    tl.boundary.plot(ax=ax_k, color=C_S2, lw=0.8, zorder=3)
    aoi_m.plot(ax=ax_k, fc="#222222", ec="none", zorder=4)
    kb = np.vstack([fr.total_bounds, tl.total_bounds]) if len(fr) else tl.total_bounds[None]
    kx0, ky0, kx1, ky1 = kb[:, 0].min(), kb[:, 1].min(), kb[:, 2].max(), kb[:, 3].max()
    kp = 0.03 * max(kx1 - kx0, ky1 - ky0)
    ax_k.set_xlim(kx0 - kp, kx1 + kp), ax_k.set_ylim(ky0 - kp, ky1 + kp)
    ax_k.set_aspect("equal")
    lonlat_ticks(ax_k, 2.0)
    ax_k.tick_params(labelsize=5)
    ax_k.set_title("Regional key: full footprints", fontsize=6.5, loc="left", pad=2)
    fig.legend(handles=[Line2D([], [], color=C_S2, lw=1.4, label=f"Sentinel-2 MGRS tile ({len(tl)})"),
                        Line2D([], [], color=C_S1, lw=1.4, label=f"Sentinel-1 ascending footprint ({n_asc})"),
                        Line2D([], [], color=C_S1, lw=1.4, ls=(0, (4, 2.5)), label=f"Sentinel-1 descending footprint ({n_desc})"),
                        Patch(fc="#ffffff59", ec="#222222", label="Study area (map); black in the key")],
               loc="upper left", bbox_to_anchor=(0.75, 0.215), fontsize=6, frameon=False, handlelength=2.0)
    ax_b.set_title("(b) Sentinel-2 tiles (Sentinel-1 in the key below)", fontsize=8, loc="left", pad=3)
    fig.text(0.99, 0.002, ATTRIBUTION + "; basemap (b) © OpenStreetMap contributors", ha="right", va="bottom",
             fontsize=5, color="#555555")

    out = ensure_dir("outputs/figures/maps/location") / "location_map"
    fig.savefig(f"{out}.png", dpi=args.dpi)
    fig.savefig(f"{out}.pdf", dpi=args.dpi)
    tnames = ", ".join(sorted(tl.tile))
    Path(f"{out}_caption.txt").write_text(
        f"Study area. (a) Esri / Impact Observatory 10 m land use / land cover {args.year} clipped to the study area "
        f"(the surveyed part of the Tha Chin River Basin, 13,478 km²); class shares of the study area in the legend; "
        f"(b) The {len(tl)} Sentinel-2 MGRS tiles covering the study area ({tnames}) and the "
        f"recurring Sentinel-1 acquisition footprints (bounding boxes of the preprocessed GRD slices; {n_asc} ascending, "
        f"{n_desc} descending positions used at least {args.min_s1_count} times in 2021-2023), on OpenStreetMap "
        f"(© OpenStreetMap contributors). {ATTRIBUTION}.\n")
    print(f"{out}.png / .pdf; LULC shares: " + ", ".join(f"{ESRI_CLASSES[c][0]} {100 * v:.1f} %" for c, v in sorted(share.items())))


if __name__ == "__main__":
    main()
