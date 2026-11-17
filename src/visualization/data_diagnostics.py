"""Data-diagnostic figures (reference polygons, label harmonisation)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch, Rectangle

_ORIG_PALETTE = {
    "Paddy": "#5fbf4a", "Sticky Rice": "#2e8b57", "Upland Rice": "#9acd32",
    "Factory Cassava": "#c49a3a", "Cassava": "#8b5a2b",
    "Factory Sugarcane": "#b84fd1", "Chewing Sugarcane": "#e08ee8",
    "Corn": "#f2d541", "Corn(Seed)": "#d4a017", "Baby Corn": "#ff8c00",
    "Sweet Corn": "#ffb347", "Specialty Corn": "#cd853f", "Corn(Fresh)": "#ffdab9",
}


def savefig(fig, stem: str | Path, dpi: int = 300) -> None:
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def class_cmap(classes: pd.DataFrame, exclude_code: int = 255):
    """Discrete colormap indexed by raster code (0 = transparent, exclude = black)."""
    max_code = max(int(classes.code.max()), exclude_code)
    colors = ["#ffffff00"] * (max_code + 1)
    for _, r in classes.iterrows():
        colors[int(r.code)] = r.color
    colors[exclude_code] = "#000000"
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, max_code + 1.5), cmap.N)
    return cmap, norm


def plot_reference_polygons(gdf, stem, class_col: str = "crop_name", zoom_size_m: float = 3000.0) -> None:
    """Overview (centroids coloured by class) + zoom window with real polygon outlines."""
    cent = gdf.geometry.centroid
    fig, (ax, axz) = plt.subplots(1, 2, figsize=(15, 9), gridspec_kw={"width_ratios": [1.1, 1]})
    order = gdf[class_col].value_counts().index.tolist()
    for name in order:  # most frequent first, rare classes drawn on top
        m = (gdf[class_col] == name).to_numpy()
        ax.scatter(cent.x.values[m], cent.y.values[m], s=0.05 if m.sum() > 50000 else 0.6,
                   c=_ORIG_PALETTE.get(name, "#777777"), rasterized=True, linewidths=0)
    if "province" in gdf:
        for prov, g in cent.groupby(gdf["province"].values):
            ax.annotate(prov, (np.median(g.x), np.median(g.y)), fontsize=9, ha="center",
                        bbox=dict(boxstyle="round", fc="white", alpha=0.7))
    ax.set_aspect("equal")
    ax.set_title(f"Reference parcels (n={len(gdf):,}) - centroids by {class_col}")
    ax.set_xlabel(f"Easting ({gdf.crs.to_string()})")
    ax.set_ylabel("Northing")

    # zoom on the densest non-paddy area so minority crops are visible
    minority = gdf[~gdf[class_col].isin(["Paddy"])]
    ref = minority if len(minority) else gdf
    mc = ref.geometry.centroid
    H, xe, ye = np.histogram2d(mc.x, mc.y, bins=60)
    i, j = np.unravel_index(np.argmax(H), H.shape)
    cx, cy = (xe[i] + xe[i + 1]) / 2, (ye[j] + ye[j + 1]) / 2
    half = zoom_size_m / 2
    sub = gdf.cx[cx - half: cx + half, cy - half: cy + half]
    for name, g in sub.groupby(class_col):
        g.plot(ax=axz, facecolor=_ORIG_PALETTE.get(name, "#777777"), edgecolor="k", linewidth=0.2, alpha=0.55)
    axz.set_xlim(cx - half, cx + half)
    axz.set_ylim(cy - half, cy + half)
    axz.set_aspect("equal")
    axz.set_title(f"Zoom {zoom_size_m / 1000:.0f} km - all crop years overlaid (n={len(sub):,})")
    ax.add_patch(Rectangle((cx - half, cy - half), 2 * half, 2 * half, fill=False, ec="red", lw=1.5))
    handles = [Patch(color=_ORIG_PALETTE.get(n, "#777777"), label=f"{n} ({(gdf[class_col] == n).sum():,})") for n in order]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    savefig(fig, stem)


ESRI_COLORS = {1: ("Water", "#419bdf"), 2: ("Trees", "#397d49"), 4: ("Flooded veg.", "#7a87c6"),
               5: ("Crops", "#e49635"), 7: ("Built area", "#c4281b"), 8: ("Bare ground", "#a59b8f"),
               9: ("Snow/ice", "#a8ebff"), 10: ("Clouds", "#616161"), 11: ("Rangeland", "#e3e2c3")}


def _read(path, window=None, out_shape=None):
    import rasterio
    from rasterio.enums import Resampling

    with rasterio.open(path) as s:
        return s.read(1, window=window, out_shape=out_shape, resampling=Resampling.nearest)


def plot_harmonization(season_dir, classes: pd.DataFrame, stem, window=None, decimate: int = 20,
                       exclude_code: int = 255, title: str = "", basemap: np.ndarray | None = None,
                       attribution: str = "") -> None:
    """Original vector | ESRI | merged label | label source, for a window or the decimated full grid.

    basemap: optional RGB array (h, w, 3) already on the panel's pixel grid (e.g. OpenStreetMap warped by
    scripts/03b_harmonization_figures.py); unlabelled pixels are then transparent over it. Each panel carries its own
    legend inside the map (2026-10-27)."""
    import rasterio

    season_dir = Path(season_dir)
    with rasterio.open(season_dir / "labels.tif") as s:
        H, W = s.height, s.width
    out_shape = None if window is not None else (H // decimate, W // decimate)
    vec = _read(season_dir / "vector_class.tif", window, out_shape)
    esri = _read(season_dir / "esri_class.tif", window, out_shape)
    lab = _read(season_dir / "labels.tif", window, out_shape)
    src = _read(season_dir / "label_source.tif", window, out_shape)

    cmap, norm = class_cmap(classes, exclude_code)
    ecolors = ["#ffffff"] * 12
    for k, (_, c) in ESRI_COLORS.items():
        ecolors[k] = c
    ecmap = ListedColormap(ecolors)
    scmap = ListedColormap(["#ffffff", "#2b8cbe", "#fdae61", "#000000"])

    # panel size from the data aspect (full extent is ~1.9x taller than wide), panels close together
    h, w = lab.shape
    ph = 6.0 if window is None else 4.2                     # panel height (in)
    pw = ph * w / h
    fh = ph + 0.9
    fig, axs = plt.subplots(1, 4, figsize=(4 * pw + 0.5, fh))
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.55 / fh, bottom=0.3 / fh, wspace=0.04)
    if basemap is not None:
        for a in axs:
            a.imshow(basemap[:h, :w], interpolation="bilinear")
    nan0 = lambda a: np.where(a == 0, np.nan, a)            # 0 = no label / no data -> transparent (basemap shows)
    axs[0].imshow(nan0(vec), cmap=cmap, norm=norm, interpolation="nearest")
    axs[0].set_title("Vector crop labels (season-eligible)")
    axs[1].imshow(nan0(esri), cmap=ecmap, vmin=-0.5, vmax=11.5, interpolation="nearest")
    axs[1].set_title("ESRI 10 m LULC (original classes)")
    axs[2].imshow(nan0(lab), cmap=cmap, norm=norm, interpolation="nearest")
    axs[2].set_title("Harmonised label")
    axs[3].imshow(nan0(src), cmap=scmap, vmin=-0.5, vmax=3.5, interpolation="nearest")
    axs[3].set_title("Label source")
    for a in axs:
        a.set_xticks([]), a.set_yticks([])
        a.title.set_fontsize(9)
    h1 = [Patch(color=r.color, label=r["name"]) for _, r in classes.iterrows()] + [Patch(color="k", label="Excluded")]
    h2 = [Patch(color=c, label=n) for k, (n, c) in ESRI_COLORS.items() if k not in (9, 10)]
    h3 = [Patch(color=c, label=n) for c, n in zip(["#2b8cbe", "#fdae61", "#000000"], ["Vector", "ESRI", "Excluded"])]
    # legends inside each map (lower left: outside the basin in the full-extent panels)
    kw = dict(loc="lower left", fontsize=6.5 if window is None else 6, framealpha=0.85, edgecolor="#999999",
              handlelength=1.1, handletextpad=0.4, labelspacing=0.25, borderpad=0.4, fancybox=False)
    axs[0].legend(handles=h1, **kw)
    axs[1].legend(handles=h2, **kw)
    axs[2].legend(handles=h1, **kw)
    axs[3].legend(handles=h3, **kw)
    if attribution:
        fig.text(0.5, 0.008, attribution, ha="center", va="bottom", fontsize=6, color="#444")
    fig.suptitle(title, fontsize=11)
    savefig(fig, stem)
