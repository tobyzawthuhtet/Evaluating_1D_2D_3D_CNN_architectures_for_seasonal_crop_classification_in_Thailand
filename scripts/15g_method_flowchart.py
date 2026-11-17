#!/usr/bin/env python
"""Publication figure: methodological flow chart of the 7-class seasonal crop classification workflow.

    python scripts/15g_method_flowchart.py

Boxes follow the configured pipeline (configs/*.yaml): data sources -> preprocessing -> labels and spatial split ->
sample extraction -> models -> experiments -> evaluation and mapping. Drawn in mm on a 180 mm wide canvas.
Outputs: outputs/figures/method/fig_method_flowchart.{pdf,png} (600 dpi)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.common.config import ensure_dir

FONT, INK, INK2, MM = "Nimbus Sans", "#1a1a1a", "#555555", 1 / 25.4
W, H = 180, 228                                        # canvas (mm)
# phase colours (fill, edge)
PH = {"data": ("#e8f1fb", "#4c78a8"), "prep": ("#eef7ec", "#54a24b"), "label": ("#fdf1e3", "#e8902c"),
      "sample": ("#f3eefa", "#8e6bbf"), "model": ("#fbecec", "#d0524d"), "exp": ("#fff8dd", "#c9a227"),
      "out": ("#eceff3", "#5a6b7d")}


def box(ax, x, y, w, h, title, body, phase, title_size=6.6, body_size=5.6):
    """Box with top-left corner (x, y) in mm (y downwards); bold title + body lines."""
    fc, ec = PH[phase]
    ax.add_patch(FancyBboxPatch((x, H - y - h), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, H - y - 2.3, title, ha="center", va="top", fontsize=title_size, fontweight="bold", color=INK)
    if body:
        ax.text(x + w / 2, H - y - 6.3, body, ha="center", va="top", fontsize=body_size, color=INK2, linespacing=1.3)
    return (x, y, w, h)


def arrow(ax, p0, p1, rad=0.0):
    ax.add_patch(FancyArrowPatch((p0[0], H - p0[1]), (p1[0], H - p1[1]), arrowstyle="-|>", mutation_scale=7,
                                 lw=0.8, color="#444444", connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def bot(b, f=0.5):
    return (b[0] + f * b[2], b[1] + b[3])


def top(b, f=0.5):
    return (b[0] + f * b[2], b[1])


def main() -> None:
    global H
    plt.rcParams.update({"font.family": FONT, "pdf.fonttype": 42})
    H = 164
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W), ax.set_ylim(0, H), ax.axis("off")
    L, gx, R = 19, 2.5, W - 2                          # left margin (phase labels), gap, right edge
    cw = (R - L - 3 * gx) / 4
    xs = [L + i * (cw + gx) for i in range(4)]
    rows = {"data": (4, 16), "prep": (25, 25), "sample": (55, 13), "model": (73, 24), "exp": (102, 16),
            "out": (123, 18), "prod": (146, 14)}
    y, h = rows["data"]
    s2 = box(ax, xs[0], y, cw, h, "Sentinel-2 L2A", "B02-B04, B08 (10 m)\nB8A, B11, SCL (20 m)\nscene cloud <= 90 %", "data")
    s1 = box(ax, xs[1], y, cw, h, "Sentinel-1 GRD (VV, VH)",
             "orbit, thermal noise, sigma0,\nRefined Lee, terrain corr.\n(GLO-30 DEM), ~10 m", "data")
    vec = box(ax, xs[2], y, cw, h, "Field survey parcels", "crop type, crop year,\nplanting date\n(reference polygons)", "data")
    esri = box(ax, xs[3], y, cw, h, "Esri 10 m LULC", "annual land cover\n(water, trees, built area,\ncrops, ...)", "data")
    y, h = rows["prep"]
    pre = box(ax, xs[0], y, 2 * cw + gx, h, "Feature preparation (EPSG:32647, 10 m grid)",
              "S2: SCL cloud / shadow mask (+2 px dilation) -> NDVI, EVI, SAVI, NDWI\n"
              "S1: sigma0 averaged in linear power, converted to dB\n"
              "Weekly composites (7-day bins from the season start)\n"
              "Seasonal data cubes, 6 features x T weeks, crop years 2022 and 2023:\n"
              "cool T = 18 (14 Oct-14 Feb), hot T = 13 (14 Feb-14 May),\nwet T = 22 (14 May-14 Oct)", "prep")
    lab = box(ax, xs[2], y, cw, h, "Label harmonisation",
              "season-eligible parcels + Esri\nnon-crop classes -> 7 classes:\nCassava, Corn (incl. minor corn),\n"
              "Paddy, Sugarcane, Water,\nTrees, Built Area", "label")
    spl = box(ax, xs[3], y, cw, h, "Spatial split",
              "5 km blocks -> train / val / test\n70 / 15 / 15 (405 / 103 / 94)\n320 m buffer between\n"
              "partitions; linked fields\nkept together (no leakage)", "label")
    y, h = rows["sample"]
    smp = box(ax, L, y, R - L, h, "Sample extraction (8 x 8 px patches, T x 6 features)",
              "Training anchors >= 8 px apart (no shared pixel), <= 60 000 per class; validation / test complete "
              "(<= 15 000 per class)\nGap filling (linear) + zero-phase Butterworth smoothing; day-of-year phenology "
              "inputs (green-up, peak, senescence) for the 3D CNN + DoY", "sample", body_size=5.5)
    y, h = rows["model"]
    mdl = box(ax, L, y, R - L, h, "Classifiers (selection on validation macro-F1)", "", "model")
    names = ["Random Forest", "1D CNN", "1D CNN-LSTM", "2D CNN", "3D CNN", "3D CNN + DoY"]
    kinds = ["pixel time series", "pixel time series", "pixel time series", "8 x 8 patch", "8 x 8 x T cube",
             "cube + phenology"]
    mw = (R - L - 4 - 5 * 1.6) / 6
    for k, (n, kd) in enumerate(zip(names, kinds)):
        x = L + 2 + k * (mw + 1.6)
        ax.add_patch(FancyBboxPatch((x, H - y - 16.5), mw, 9.5, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc="white", ec=PH["model"][1], lw=0.6))
        ax.text(x + mw / 2, H - y - 9.6, n, ha="center", va="center", fontsize=5.8, fontweight="bold", color=INK)
        ax.text(x + mw / 2, H - y - 13.8, kd, ha="center", va="center", fontsize=5.0, color=INK2)
    ax.text(L + (R - L) / 2, H - y - 20.0, "class-weighted cross-entropy, AdamW, dihedral augmentation of patches, "
            "early stopping (patience 5)", ha="center", va="center", fontsize=5.3, color=INK2)
    y, h = rows["exp"]
    ew = (R - L - gx) / 2
    expa = box(ax, L, y, ew, h, "Experiment A - model comparison",
               "full season, all 6 features, full stride-8 training set\n6 models x 3 seasons (18 runs, seed 42)", "exp")
    inc = box(ax, L + ew + gx, y, ew, h, "Incremental analysis - earliness",
              "6 cumulative feature sets (NDVI ... +VH) x week counts\n(1, every 2nd, full) x 6 models x 3 seasons\n"
              "(1 080 runs; 25 % stratified subset, <= 10 epochs)", "exp")
    y, h = rows["out"]
    ow = (R - L - 2 * gx) / 3
    ev = box(ax, L, y, ow, h, "Test evaluation",
             "spatially held-out test blocks,\nevaluated once: OA, macro-F1,\nper-class F1, confusion matrices", "out")
    mp = box(ax, L + ow + gx, y, ow, h, "Crop maps",
             "4 sites (15 km): all models, early\nvs full season; whole basin\n(81 tiles, 10 m) + map accuracy", "out")
    ear = box(ax, L + 2 * (ow + gx), y, ow, h, "Response surfaces & earliness",
              "accuracy vs features x weeks;\nearly pair = first week with\nvalidation OA >= 75 %", "out")
    y, h = rows["prod"]
    prod = box(ax, L, y, R - L, h, "Products",
               "model ranking per season  |  10 m seasonal crop maps of the Tha Chin River Basin  |  "
               "earliest reliable mapping week\nmodel selection always on validation; test blocks only for reporting",
               "out")

    # ---- arrows (no crossings) ----
    arrow(ax, bot(s2), top(pre, 0.25))
    arrow(ax, bot(s1), top(pre, 0.75))
    arrow(ax, bot(vec), top(lab, 0.35))
    arrow(ax, bot(esri, 0.15), top(lab, 0.85), rad=0.2)
    arrow(ax, (lab[0] + lab[2], lab[1] + lab[3] / 2), (spl[0], spl[1] + spl[3] / 2))
    for b in (pre, lab, spl):
        arrow(ax, bot(b), (b[0] + b[2] / 2, smp[1]))
    arrow(ax, bot(smp), top(mdl))
    arrow(ax, bot(mdl, 0.25), top(expa))
    arrow(ax, bot(mdl, 0.75), top(inc))
    arrow(ax, bot(expa, 0.33), top(ev))
    arrow(ax, bot(expa, 0.85), top(mp, 0.25))
    arrow(ax, bot(inc, 0.15), top(mp, 0.75))
    arrow(ax, bot(inc, 0.67), top(ear))
    for b in (ev, mp, ear):
        arrow(ax, bot(b), (b[0] + b[2] / 2, prod[1]))
    # ---- phase labels (left) ----
    for name, key, ph in (("Data", "data", "data"), ("Preparation", "prep", "prep"), ("Samples", "sample", "sample"),
                          ("Models", "model", "model"), ("Experiments", "exp", "exp"), ("Outputs", "out", "out"),
                          ("Products", "prod", "out")):
        y, h = rows[key]
        ax.text(L / 2, H - y - h / 2, name, ha="center", va="center", fontsize=6.2, fontweight="bold", color=PH[ph][1])
    out = ensure_dir("outputs/figures/method") / "fig_method_flowchart"
    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}.png", dpi=600)
    print(f"{out}.pdf\n{out}.png")

if __name__ == "__main__":
    main()
