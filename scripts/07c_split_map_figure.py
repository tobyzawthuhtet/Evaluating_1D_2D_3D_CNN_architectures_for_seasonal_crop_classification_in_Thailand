#!/usr/bin/env python
"""Stage 07c - map of the spatial split (5 km blocks, train / val / test) on an OpenStreetMap basemap.

    python scripts/07c_split_map_figure.py

Blocks of data/processed/spatial_splits/blocks.gpkg (copied unchanged from the 8-class project, so the split is
identical) drawn semi-transparent over the cached OSM basemap of scripts/03b_harmonization_figures.py
(outputs/basin/basemap_osm_z11.tif, Web Mercator); basin outline in black; legend with the block counts.
Outputs: outputs/reports/splits/split_map.{png,pdf}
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
from matplotlib.patches import Patch

from src.common.config import ensure_dir, resolve
from src.visualization.data_diagnostics import savefig
from src.visualization.split_plots import PART_COLORS

ATTRIBUTION = "Basemap © OpenStreetMap contributors (openstreetmap.org/copyright)"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alpha", type=float, default=0.55, help="block opacity over the basemap")
    args = ap.parse_args()
    blocks = gpd.read_file(resolve("data/processed/spatial_splits/blocks.gpkg")).to_crs("EPSG:3857")
    aoi = gpd.read_file(resolve("data/interim/aoi.gpkg")).to_crs("EPSG:3857")
    bm_p = resolve("outputs/basin/basemap_osm_z11.tif")
    fig, ax = plt.subplots(figsize=(7, 11), layout="constrained")
    if bm_p.exists():
        with rasterio.open(bm_p) as src:
            b = src.bounds
            ax.imshow(src.read().transpose(1, 2, 0), extent=(b.left, b.right, b.bottom, b.top), interpolation="bilinear")
    else:
        print(f"{bm_p} missing - drawn without basemap (run scripts/03b_harmonization_figures.py --fetch-basemap)")
    for p, c in PART_COLORS.items():
        sub = blocks[blocks.partition == p]
        if len(sub):
            sub.plot(ax=ax, color=c, alpha=args.alpha, edgecolor="white", linewidth=0.4)
    aoi.boundary.plot(ax=ax, color="k", linewidth=1.2)
    x0, y0, x1, y1 = blocks.total_bounds
    pad = 0.03 * max(x1 - x0, y1 - y0)
    ax.set_xlim(x0 - pad, x1 + pad), ax.set_ylim(y0 - pad, y1 + pad)
    n = blocks.partition.value_counts()
    ax.legend(handles=[Patch(color=c, alpha=args.alpha, label=f"{p} ({n.get(p, 0)} blocks)")
                       for p, c in PART_COLORS.items()] + [Patch(fc="none", ec="k", lw=1.2, label="Basin (working AOI)")],
              loc="lower left", fontsize=9, framealpha=0.9)
    ax.set_title("Geographic partitions (5 km blocks) and working AOI")
    ax.set_xticks([]), ax.set_yticks([])
    if bm_p.exists():
        ax.text(0.99, 0.005, ATTRIBUTION, transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color="#333",
                bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
    out = ensure_dir("outputs/reports/splits") / "split_map"
    savefig(fig, out)
    print(f"{out}.png / .pdf")


if __name__ == "__main__":
    main()
