#!/usr/bin/env python
"""Publication figure: survey crop labels of one crop year - detailed crop types vs re-aggregated crop classes.

    python scripts/03c_crop_label_map.py                 # crop year 2022, whole basin
    python scripts/03c_crop_label_map.py --year 2023

All reference parcels of the crop year (data/interim/vectors/reference_parcels.parquet, valid geometries, inside the
basin), drawn as polygons over the cached OpenStreetMap basemap (outputs/basin/basemap_osm_z11.tif). Panel (a): the
13 detailed survey crop types - the main type of each class pale (a tint of its class colour), every minor type that
the re-aggregation merges in a distinct strong colour with an outline, so small parcels stay visible at basin scale
(drawn on top); panel (b): the same parcels re-aggregated to the 4 crop classes of the 7-class schema
(configs/labels.yaml vector_class_map, class colours). Legends inside each map; details and attribution in the
caption file.
Outputs: outputs/figures/labels/crop_labels_<year>.{png,pdf}, _caption.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rasterio
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import Patch

from src.common.config import ensure_dir, load_config, resolve

FONT, INK, INK2, MM = "Nimbus Sans", "#1a1a1a", "#555555", 1 / 25.4
OSM_ATTRIBUTION = "Basemap © OpenStreetMap contributors"


# minor (merged) detailed types: distinct strong colours, none close to the class colours or the OSM basemap
MINOR_COLORS = ["#E7298A", "#1B9E77", "#7B3294", "#000000", "#A6761D", "#00C5CD", "#D7191C", "#3A5FCD", "#8C8C00",
                "#FF7F00", "#4D4D4D"]


def tint(base: str, f: float = 0.55) -> str:
    """Colour mixed towards white by fraction f."""
    r = np.array(to_rgb(base))
    return to_hex(r + (1 - r) * f)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2022)
    ap.add_argument("--dpi", type=int, default=400)
    args = ap.parse_args()
    cfg = load_config()
    lab = cfg["labels"]
    cls = {c["code"]: c for c in lab["classes"]}
    vmap = lab["vector_class_map"]
    par = gpd.read_parquet(resolve("data/interim/vectors/reference_parcels.parquet"),
                           columns=["crop_name", "crop_year", "geometry_ok", "geometry"])
    par = par[(par.crop_year == args.year) & par.geometry_ok].copy()
    aoi = gpd.read_file(resolve("data/interim/aoi.gpkg")).to_crs(par.crs)
    par = par[par.intersects(aoi.union_all())]
    par["code"] = par.crop_name.map(vmap).astype("Int64")
    par = par[par.code.isin([c for c in cls if c in (1, 2, 3, 4)])]
    par = par.to_crs("EPSG:3857")
    aoi = aoi.to_crs("EPSG:3857")

    # colours: main type of each class = pale tint of the class colour; minor (merged) types = distinct strong colours
    counts = par.crop_name.value_counts()
    main = {code: next(t for t in counts.index if vmap.get(t) == code) for code in (1, 2, 3, 4)}
    minor = [t for code in (1, 2, 3, 4) for t in counts.index if vmap.get(t) == code and t != main[code]]
    dcol = {main[c]: tint(cls[c]["color"]) for c in main} | dict(zip(minor, MINOR_COLORS))

    plt.rcParams.update({"font.family": FONT, "font.size": 6.5, "pdf.fonttype": 42})
    bm = resolve("outputs/basin/basemap_osm_z11.tif")
    with rasterio.open(bm) as src:
        b, img = src.bounds, src.read().transpose(1, 2, 0)
    x0, y0, x1, y1 = aoi.total_bounds
    pad = 0.03 * max(x1 - x0, y1 - y0)
    ext = (max(x0 - pad, b.left), min(x1 + pad, b.right), max(y0 - pad, b.bottom), min(y1 + pad, b.top))  # no blank edge
    pw = 86 * MM
    fig, axs = plt.subplots(1, 2, figsize=(2 * pw + 8 * MM, pw * (ext[3] - ext[2]) / (ext[1] - ext[0]) + 14 * MM))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.01, wspace=0.03)
    for ax in axs:
        ax.imshow(img, extent=(b.left, b.right, b.bottom, b.top), interpolation="bilinear", zorder=0)
        ax.set_xlim(ext[0], ext[1]), ax.set_ylim(ext[2], ext[3])
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.5), s.set_edgecolor("#888888")
    for t in main.values():                                     # (a) main types pale, underneath
        par[par.crop_name == t].plot(ax=axs[0], color=dcol[t], linewidth=0, zorder=2)
    for t in sorted(minor, key=lambda t: -counts[t]):           # minor types outlined on top, rarest last
        par[par.crop_name == t].plot(ax=axs[0], fc=dcol[t], ec=dcol[t], linewidth=0.9, zorder=4)
    for code in sorted((1, 2, 3, 4), key=lambda c: -(par.code == c).sum()):      # (b) classes, rarest on top
        par[par.code == code].plot(ax=axs[1], color=cls[code]["color"], linewidth=0, zorder=2)
    for ax in axs:
        aoi.boundary.plot(ax=ax, color="#222222", linewidth=0.7, zorder=5)
    # legends inside the maps (upper right lies outside the basin)
    nice = lambda t: t.replace("(", " (")
    h1 = []
    for code in (1, 2, 3, 4):
        h1.append(Patch(fc="none", ec="none", label=cls[code]["name"]))
        h1.append(Patch(fc=dcol[main[code]], ec="none", label=f"  {nice(main[code])} ({counts[main[code]]:,}, main type)"))
        h1 += [Patch(fc=dcol[t], ec="none", label=f"  {nice(t)} ({counts[t]:,})") for t in minor if vmap.get(t) == code]
    leg = axs[0].legend(handles=h1, loc="upper right", fontsize=5.6, framealpha=0.88, edgecolor="#bbbbbb",
                        handlelength=1.1, handletextpad=0.4, labelspacing=0.22, borderpad=0.5, fancybox=False)
    for txt in leg.get_texts():
        if txt.get_text() in [cls[c]["name"] for c in (1, 2, 3, 4)]:
            txt.set_fontweight("bold")
    h2 = [Patch(fc=cls[c]["color"], ec="none", label=f"{cls[c]['name']} ({(par.code == c).sum():,})")
          for c in (1, 2, 3, 4)]
    axs[1].legend(handles=h2, loc="upper right", fontsize=6.2, framealpha=0.88, edgecolor="#bbbbbb",
                  handlelength=1.2, handletextpad=0.5, labelspacing=0.35, borderpad=0.6, fancybox=False)
    for ax, t in zip(axs, ("(a) Detailed crop types (minor types highlighted)", "(b) Re-aggregated crop classes")):
        ax.set_title(t, fontsize=8, loc="left", pad=3)
        ax.text(0.99, 0.006, OSM_ATTRIBUTION, transform=ax.transAxes, ha="right", va="bottom", fontsize=4.8,
                color="#444444")
    fig.suptitle(f"Crop reference labels, {args.year}", fontsize=10, fontweight="bold", y=0.99)
    out = ensure_dir("outputs/figures/labels") / f"crop_labels_{args.year}"
    fig.savefig(f"{out}.png", dpi=args.dpi)
    fig.savefig(f"{out}.pdf", dpi=args.dpi)
    Path(f"{out}_caption.txt").write_text(
        f"Crop reference labels of the {args.year} crop year in the Tha Chin River Basin: {len(par):,} surveyed parcels "
        f"(valid geometries, inside the basin). (a) The {len(counts)} detailed survey crop types: the main type of each "
        "class in a pale tint of its class colour, the minor types merged by the re-aggregation in distinct colours, "
        "outlined and drawn on top so that small parcels remain visible at basin scale; (b) the same parcels re-aggregated to the four crop classes of the 7-class schema "
        "(minor corn types merged into Corn, rice types into Paddy, factory and chewing sugarcane into Sugarcane, "
        "factory and other cassava into Cassava). Parcel counts in the legends. Non-crop classes (water, trees, built "
        f"area) come from the Esri land-cover map and are not shown. {OSM_ATTRIBUTION}.\n")
    print(f"{out}.png / .pdf: {len(par):,} parcels, {len(counts)} detailed types")


if __name__ == "__main__":
    main()
