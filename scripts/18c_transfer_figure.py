#!/usr/bin/env python
"""Stage 18c - publication figure: transferability of the frozen 3D CNN encoders (stage 18 results).

    python scripts/18c_transfer_figure.py [--metric macro_f1|overall_accuracy] [--n 100]

(a) test score vs total labelled training samples (log) for a Random Forest on the raw time series, an untrained 3D CNN,
    the frozen 3D CNN and the frozen 3D CNN + DoY; star = end-to-end 3D CNN trained on the whole training set.
(b) change vs the raw-time-series Random Forest at --n samples per class: untrained encoder, frozen encoder, end-to-end.
(c) per-class F1 gain of the frozen 3D CNN over the raw time series at --n samples per class.
Means over the five draws. Full page width (180 mm). Outputs: outputs/transfer_rf/figures/fig_transferability_<metric>.pdf
and .png (600 dpi), and a draft caption in fig_transferability_<metric>_caption.txt.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from src.common.config import load_config, resolve

INK, INK2, GRID = "#1a1a1a", "#555555", "#e6e6e6"
BLUE, AQUA, ORANGE, GREY = "#2a78d6", "#1baf7a", "#eb6834", "#555555"
SER = [("raw", "Raw time series", GREY, "o", "-"),
       ("random_cnn3d", "Untrained 3D CNN", ORANGE, "^", (0, (3, 1.5))),
       ("cnn3d", "Frozen 3D CNN", BLUE, "o", "-"),
       ("cnn3d_doy", "Frozen 3D CNN + DoY", AQUA, "s", "-")]
CLASSES = ["Cassava", "Corn", "Paddy", "Sugarcane", "Water", "Trees", "Built_Area", "Unknown_Crops"]
SEASONS = ["cool", "hot", "wet"]
MM = 1 / 25.4
FONT = "Nimbus Sans"                      # metric-compatible Helvetica clone (journal sans-serif)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metric", default="macro_f1", choices=["macro_f1", "overall_accuracy"])
    ap.add_argument("--n", type=int, default=100, help="samples per class for panels b and c")
    args = ap.parse_args()
    met = args.metric
    mlab = {"macro_f1": "Macro-F1", "overall_accuracy": "Overall accuracy"}[met]
    mlow = {"macro_f1": "macro-F1", "overall_accuracy": "overall accuracy"}[met]

    res = pd.read_csv(resolve("outputs/transfer_rf/results.csv"))
    g = res.groupby(["season", "features", "n_per_class"]).mean(numeric_only=True).reset_index()
    gsd = res.groupby(["season", "features", "n_per_class"]).std(numeric_only=True).reset_index()
    tm = pd.read_csv(resolve("outputs/results/test_metrics.csv"))
    T = load_config()["preprocessing"]["temporal"]["timesteps"]
    e2e = {s: tm[tm.run_id == f"A_cnn3d_{s}_T{T[s]}_NESNVVVH_vreg_s42"].iloc[0] for s in SEASONS}
    n_e2e = {s: sum(json.loads(resolve(f"data/processed/samples/{s}_meta.json").read_text())["counts"]["train"].values())
             for s in SEASONS}

    def sel(s, f, n=None):
        d = g[(g.season == s) & (g.features == f)]
        return d[d.n_per_class == n] if n else d

    plt.rcParams.update({
        "font.family": FONT, "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT, "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5, "xtick.minor.width": 0.4, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "savefig.facecolor": "white", "figure.facecolor": "white"})
    fig = plt.figure(figsize=(180 * MM, 118 * MM))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.02], hspace=0.55, wspace=0.12,
                          left=0.075, right=0.955, top=0.9, bottom=0.08)
    axA = [fig.add_subplot(gs[0, i]) for i in range(3)]
    gsb = gs[1, :].subgridspec(1, 2, width_ratios=[1.25, 1], wspace=0.32)
    axB, axC = fig.add_subplot(gsb[0]), fig.add_subplot(gsb[1])

    # ---------------- (a) labelled samples needed
    ya = [100 * g[met].min(), 100 * g[met].max()] + [100 * getattr(e2e[s], met) for s in SEASONS]
    ylo, yhi = 5 * np.floor(min(ya) / 5) - 1, 5 * np.ceil(max(ya) / 5) + 1
    for k, (ax, s) in enumerate(zip(axA, SEASONS)):
        d = {f: sel(s, f).sort_values("n_per_class") for f, *_ in SER}
        ax.fill_between(d["cnn3d"].n_train, 100 * d["raw"][met], 100 * d["cnn3d"][met], color=BLUE, alpha=0.08, lw=0)
        for f, lab, col, mk, ls in SER:
            sd = gsd[(gsd.season == s) & (gsd.features == f)].set_index("n_per_class")[met]
            ax.errorbar(d[f].n_train, 100 * d[f][met], yerr=100 * sd.reindex(d[f].n_per_class).fillna(0).values,
                        color=col, ls=ls, lw=1.2, marker=mk, ms=3, markeredgecolor="white", markeredgewidth=0.5,
                        elinewidth=0.7, capsize=1.2, capthick=0.7, zorder=3, clip_on=False)
        ye = 100 * getattr(e2e[s], met)
        ax.axhline(ye, color=INK, lw=0.6, ls=":", zorder=1)
        ax.plot(n_e2e[s], ye, marker="*", ms=7, color=INK, markeredgecolor="white", markeredgewidth=0.4, zorder=4,
                clip_on=False)
        ax.set_xscale("log")
        ax.set_xlim(150, 1e6)
        ax.set_xticks([1e3, 1e4, 1e5, 1e6], ["$10^3$", "$10^4$", "$10^5$", "$10^6$"])
        ax.set_ylim(ylo, yhi)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_title(f"{s.capitalize()} season", pad=3)
        if k:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel(f"Test {mlow} (%)")
    axA[1].set_xlabel("Labelled training samples (total)")
    handles = [Line2D([], [], color=c, ls=ls, lw=1.2, marker=mk, ms=3, markeredgecolor="white", markeredgewidth=0.5)
               for _, _, c, mk, ls in SER] + [Line2D([], [], color=INK, ls=":", lw=0.6, marker="*", ms=7,
                                                    markeredgecolor="white", markeredgewidth=0.4)]
    labels = [lab for _, lab, *_ in SER] + ["End-to-end 3D CNN"]
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.52, 0.995),
               handlelength=2.0, columnspacing=1.0, handletextpad=0.5)

    # ---------------- (b) where the gain comes from
    n = args.n
    bars = [("random_cnn3d", "Untrained 3D CNN", ORANGE), ("cnn3d", "Frozen 3D CNN", BLUE),
            ("e2e", "End-to-end 3D CNN", INK)]
    w = 0.24
    for i, s in enumerate(SEASONS):
        raw = sel(s, "raw", n)[met].iloc[0]
        for j, (f, lab, col) in enumerate(bars):
            v = getattr(e2e[s], met) if f == "e2e" else sel(s, f, n)[met].iloc[0]
            dv = 100 * (v - raw)
            xb = i + (j - 1) * (w + 0.02)
            axB.bar(xb, dv, w, color=col, label=lab if i == 0 else None, zorder=3, linewidth=0)
            axB.text(xb, dv + (0.4 if dv >= 0 else -0.4), f"{dv:+.1f}", ha="center",
                     va="bottom" if dv >= 0 else "top", fontsize=6, color=INK)
    axB.axhline(0, color=INK2, lw=0.6)
    axB.set_xticks(range(3), [s.capitalize() for s in SEASONS])
    axB.tick_params(axis="x", length=0)
    axB.set_ylabel(f"Δ {mlow} vs raw (pp)")
    axB.grid(axis="y", color=GRID, lw=0.5)
    axB.set_axisbelow(True)
    lo_b, hi_b = axB.get_ylim()
    axB.set_ylim(lo_b - 0.5, hi_b + 3.5)
    axB.legend(frameon=False, loc="upper left", ncol=3, handlelength=1.2, columnspacing=1.0, borderaxespad=0.1)
    axB.spines["bottom"].set_visible(False)

    # ---------------- (c) which classes benefit
    mat = np.array([[100 * (sel(s, "cnn3d", n)[f"f1_{c}"].iloc[0] - sel(s, "raw", n)[f"f1_{c}"].iloc[0])
                     for s in SEASONS] for c in CLASSES])
    vmax = 5 * np.ceil(np.abs(mat).max() / 5)
    if (mat >= 0).all():                                   # one polarity -> sequential, one hue light -> dark
        cmap, vmin = LinearSegmentedColormap.from_list("seq", ["#e3eefc", "#86b6ef", "#2a78d6", "#0d366b"]), 0
    else:                                                  # mixed signs -> diverging, neutral midpoint
        cmap, vmin = LinearSegmentedColormap.from_list("div", ["#c34a1b", "#f0efec", "#1c5cab"]), -vmax
    im = axC.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for a in range(mat.shape[0]):
        for b in range(mat.shape[1]):
            axC.text(b, a, f"{mat[a, b]:+.0f}", ha="center", va="center", fontsize=6.5,
                     color="white" if (mat[a, b] - vmin) > 0.55 * (vmax - vmin) else INK)
    axC.set_xticks(range(3), [s.capitalize() for s in SEASONS])
    axC.set_yticks(range(len(CLASSES)), [c.replace("_", " ") for c in CLASSES])
    axC.tick_params(length=0)
    for sp in axC.spines.values():
        sp.set_visible(False)
    axC.set_xticks(np.arange(-0.5, 3), minor=True)
    axC.set_yticks(np.arange(-0.5, len(CLASSES)), minor=True)
    axC.tick_params(which="minor", length=0)
    axC.grid(which="minor", color="white", lw=1.5)
    cb = fig.colorbar(im, ax=axC, fraction=0.05, pad=0.03, aspect=22)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6, length=2, width=0.5)
    cb.set_label("Δ F1 (pp)", fontsize=6.5)

    for ax, letter, x in ((axA[0], "a", -0.2), (axB, "b", -0.12), (axC, "c", -0.3)):
        ax.text(x, 1.06, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="left", va="bottom")
    out = resolve(f"outputs/transfer_rf/figures/fig_transferability_{met}")
    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}.png", dpi=600)
    Path(f"{out}_caption.txt").write_text(caption(mlow, n) + "\n")
    print(f"{out}.pdf\n{out}.png")


def caption(metric: str, n: int) -> str:
    return (f"Transferability of the frozen 3D CNN encoders. A Random Forest (500 trees, untuned) is trained on n labelled "
            f"samples per class drawn from the validation blocks and evaluated on all test-block samples; values are means "
            f"of five random draws. (a) Test {metric} against the total number of labelled training samples for four "
            f"inputs: the raw pixel time series, features of an untrained (randomly initialised) 3D CNN, and features of "
            f"the trained 3D CNN and 3D CNN + DoY encoders, frozen without fine-tuning. The shaded area is the gain of the "
            f"frozen 3D CNN over the raw time series; the star and dotted line mark the end-to-end 3D CNN trained on the "
            f"full training set. Error bars, ±1 standard deviation over the five draws (at most 2 pp at the smallest sample size and below 0.5 pp from 500 samples per class). (b) Change in test {metric} relative to the raw time series with {n} samples per class. "
            f"(c) Per-class F1 gain of the frozen 3D CNN over the raw time series with {n} samples per class. "
            f"pp, percentage points.")


if __name__ == "__main__":
    main()
