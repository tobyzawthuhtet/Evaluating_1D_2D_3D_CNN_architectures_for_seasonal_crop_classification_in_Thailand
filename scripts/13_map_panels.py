#!/usr/bin/env python
"""Stage 13 - panel figures of the crop-constrained site maps (stage 12 outputs).

    python scripts/13_map_panels.py

* outputs/figures/maps/season_<instance>.png  one per season instance: rows = the 4 sites,
  columns = reference labels + every model (crop-constrained map: Unknown Crops replaced by the
  most likely crop, so predictions contain only the 7 remaining classes).
* outputs/figures/maps/site_<site>.png  one per site: rows = the 6 season instances, same columns -
  the same place across seasons, each against its own season's reference.
The reference keeps its Unknown Crops pixels (grey) - they are part of the ground truth, not of the
predictions. Panel note: held-out (val + test) score with reference Unknown Crops excluded
(metrics_heldout_known_constrained). Maps are shown in the native grid (EPSG:32647, 10 m), every
2nd pixel; nodata white.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from src.common.config import ensure_dir, load_config, resolve
from src.labels.harmonize_classes import class_tables

PRED = "outputs/predictions"
# 7-class stride-8 restart: Experiment A trains the base 3D CNNs (no "reg" variant), so the map keys have no _vreg
MODELS = [("cnn1d", "1D CNN"), ("cnn1d_lstm", "1D CNN-LSTM"), ("cnn2d", "2D CNN"), ("cnn3d", "3D CNN"),
          ("cnn3d_doy", "3D CNN + DoY"), ("random_forest", "Random Forest")]
STEP = 2


def load_codes(path: Path, band: int) -> np.ndarray | None:
    if not path.exists():
        return None
    with rasterio.open(path) as s:
        return s.read(band)[::STEP, ::STEP]


def site_label(name: str) -> str:
    return name.replace("site_", "").replace("_", " ")


def draw(ax, codes, cmap, note: str | None = None, missing: str = "not predicted yet"):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4)
    if codes is None:
        ax.text(0.5, 0.5, missing, ha="center", va="center", fontsize=7, color="#888", transform=ax.transAxes)
        return
    ax.imshow(codes, cmap=cmap, vmin=0, vmax=255, interpolation="nearest")
    if note:
        ax.text(0.02, 0.98, note, ha="left", va="top", fontsize=6, transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))


def scalebar(ax, km: float = 5.0, res_m: float = 10.0):
    px = km * 1000 / res_m / STEP
    h = ax.get_ylim()[0]
    ax.plot([px * 0.1, px * 1.1], [h * 0.94] * 2, color="black", lw=2, solid_capstyle="butt")
    ax.text(px * 0.6, h * 0.91, f"{km:g} km", ha="center", va="bottom", fontsize=6)


def panel(rows: list[tuple[str, Path]], title: str, out: Path, cmap, legend) -> int:
    ncol = 1 + len(MODELS)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(1.75 * ncol, 1.66 * len(rows) + 0.9), squeeze=False)
    n = 0
    for i, (label, d) in enumerate(rows):
        ref = load_codes(d / "reference.tif", 1)
        draw(axes[i, 0], ref, cmap, missing="no reference yet")
        if ref is not None:
            scalebar(axes[i, 0])
        axes[i, 0].set_ylabel(label, fontsize=8)
        for j, (key, name) in enumerate(MODELS, 1):
            codes = load_codes(d / f"{key}.tif", 2)
            n += codes is not None
            draw(axes[i, j], codes, cmap)            # no per-panel scores (user request 2026-10-25)
        if i == 0:
            for j, name in enumerate(["Reference labels"] + [m[1] for m in MODELS]):
                axes[0, j].set_title(name, fontsize=8, fontweight="bold")
    fig.suptitle(title, fontsize=10, y=0.995)
    fig.legend(handles=legend, loc="lower center", ncol=len(legend), fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    note = ("Predictions: crop-constrained (Unknown Crops replaced by the most likely crop). "
            "Reference: harmonised labels incl. Unknown Crops (grey); white = not labelled / no data."
            if any(p.get_label().startswith("Unknown Crops") for p in legend) else
            "Predictions: 7-class models. Reference: harmonised labels; white = not labelled / no data.")
    fig.text(0.5, 0.032, note, ha="center", fontsize=6, color="#444")
    fig.subplots_adjust(left=0.03, right=0.995, top=1 - 0.45 / fig.get_figheight(), bottom=0.9 / fig.get_figheight(),
                        wspace=0.03, hspace=0.05)
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return n


def main() -> None:
    cfg = load_config()
    keep = set(class_tables(cfg["labels"]).name)              # honours include_unknown_crops (7-class schema)
    classes = [c for c in sorted(cfg["labels"]["classes"], key=lambda c: c["index"]) if c["name"] in keep]
    colors = np.ones((256, 4))                                   # 0 / unused codes -> white
    for c in classes:
        colors[c["code"]] = matplotlib.colors.to_rgba(c["color"])
    cmap = ListedColormap(colors)
    legend = [Patch(fc=c["color"], ec="black", lw=0.3,
                    label=c["name"] + (" (reference only)" if c["name"] == "Unknown Crops" else "")) for c in classes]
    insts = cfg["experiments"]["study"]["season_instances"]
    sites = [s["name"] for s in cfg["experiments"]["inference"]["sites"]]
    out = ensure_dir("outputs/figures/maps")
    root = resolve(PRED)
    for iid in insts:
        n = panel([(site_label(s), root / iid / s) for s in sites],
                  f"{iid.replace('_', ' ')} - 7-class maps of the 4 sites (15 km x 15 km)",
                  out / f"season_{iid}.png", cmap, legend)
        print(f"season_{iid}.png: {n}/{len(sites) * len(MODELS)} maps")
    order = sorted(insts, key=lambda i: (i.split("_")[1], ["cool", "hot", "wet"].index(i.split("_")[0])))
    for s in sites:
        n = panel([(i.replace("_", " "), root / i / s) for i in order],
                  f"{site_label(s)} - the same 15 km site across seasons (7-class) vs reference",
                  out / f"site_{s}.png", cmap, legend)
        print(f"site_{s}.png: {n}/{len(order) * len(MODELS)} maps")


if __name__ == "__main__":
    main()
