#!/usr/bin/env python
"""Publication version of the spatial-dependence figure (data/processed/spatial_splits/spatial_dependence.csv,
written by scripts/07_create_spatial_splits.py), with the values printed.

    python scripts/07b_spatial_dependence_figure.py

P(same class) of labelled pixel pairs vs their distance: (a) the four crop classes, (b) all eight classes. Bold line =
mean of the six season instances, with its value (%) at every distance; thin lines = the individual instances; dotted =
random pairs; dashed verticals = the 320 m partition gap and the 5 km block size.
Outputs: outputs/reports/splits/fig_spatial_dependence.pdf / .png (600 dpi), spatial_dependence_mean.csv, caption.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from src.common.config import resolve

FONT, INK, INK2, GRID, MM = "Nimbus Sans", "#1a1a1a", "#555555", "#e6e6e6", 1 / 25.4
SEASON_COL = {"cool": "#2a78d6", "hot": "#eb6834", "wet": "#1baf7a"}
SCOPES = [("crops_vector", "Crop classes (Cassava, Corn, Paddy, Sugarcane)"), ("all_classes", "All eight classes")]
GAP_M, BLOCK_M = 320, 5000


def main() -> None:
    df = pd.read_csv(resolve("data/processed/spatial_splits/spatial_dependence.csv"))
    mean = df.groupby(["scope", "lag_m"]).agg(p_same=("p_same", "mean"), p_min=("p_same", "min"),
                                              p_max=("p_same", "max"), random=("baseline_random", "mean")).reset_index()
    out = resolve("outputs/reports/splits")
    (100 * mean.set_index(["scope", "lag_m"])).round(1).reset_index().to_csv(out / "spatial_dependence_mean.csv", index=False)

    plt.rcParams.update({"font.family": FONT, "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.6,
                         "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "mathtext.fontset": "custom", "mathtext.rm": FONT})
    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 78 * MM), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.83, bottom=0.15, wspace=0.08)
    for k, (ax, (scope, title)) in enumerate(zip(axes, SCOPES)):
        d = df[df.scope == scope]
        for inst, di in d.groupby("instance"):
            season, year = inst.split("_")
            ax.plot(di.lag_m, 100 * di.p_same, color=SEASON_COL[season], lw=0.7, alpha=0.55,
                    ls="-" if year == "2022" else (0, (3, 1.5)), zorder=2)
        m = mean[mean.scope == scope]
        ax.plot(m.lag_m, 100 * m.p_same, color=INK, lw=1.6, marker="o", ms=3.2, markeredgecolor="white",
                markeredgewidth=0.5, zorder=4)
        for x, y in zip(m.lag_m, 100 * m.p_same):
            ax.annotate(f"{y:.0f}", (x, y), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                        fontsize=6, color=INK, zorder=5,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
        rnd = 100 * m.random.mean()
        ax.axhline(rnd, color=INK2, lw=0.7, ls=":")
        ax.text(11, rnd - 1.2, f"random pairs: {rnd:.0f} %", fontsize=6, color=INK2, va="top")
        for xv, lab in ((GAP_M, "320 m gap"), (BLOCK_M, "5 km block")):
            ax.axvline(xv, color=INK2, lw=0.7, ls=(0, (4, 2)), zorder=1)
            ax.text(xv * 1.08, 3, lab, rotation=90, fontsize=6, color=INK2, va="bottom", ha="left")
        g = 100 * m.set_index("lag_m").p_same
        ax.text(0.03, 0.05, f"10 m → 320 m: {g.iloc[0]:.0f} → {g.loc[GAP_M]:.0f} %\n"
                            f"320 m → 15 km: {g.loc[GAP_M]:.0f} → {g.iloc[-1]:.0f} %",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=6.3, color=INK,
                bbox=dict(boxstyle="round,pad=0.35", fc="#f4f6f9", ec="none"))
        ax.set_xscale("log")
        ax.set_xlim(8, 2e4)
        ax.set_xticks([10, 100, 1000, 10000], ["10 m", "100 m", "1 km", "10 km"])
        ax.set_ylim(0, 108)
        ax.set_yticks(range(0, 101, 20))
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_title(title, pad=4)
        ax.set_xlabel("Distance between labelled pixels")
        ax.text(-0.1 if k == 0 else -0.03, 1.04, "ab"[k], transform=ax.transAxes, fontsize=9, fontweight="bold")
    axes[0].set_ylabel("Pairs with the same class (%)")
    handles = [Line2D([], [], color=INK, lw=1.6, marker="o", ms=3.2, markeredgecolor="white")] + \
              [Line2D([], [], color=c, lw=0.9) for c in SEASON_COL.values()] + \
              [Line2D([], [], color=INK2, lw=0.9), Line2D([], [], color=INK2, lw=0.9, ls=(0, (3, 1.5)))]
    labels = ["Mean of six season instances (values in %)", "Cool season", "Hot season", "Wet season", "2022", "2023"]
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.53, 1.0),
               handlelength=2.0, columnspacing=1.3, fontsize=6.5)
    fig.savefig(out / "fig_spatial_dependence.pdf")
    fig.savefig(out / "fig_spatial_dependence.png", dpi=600)
    (out / "fig_spatial_dependence_caption.txt").write_text(
        "Spatial dependence of the reference labels: percentage of labelled pixel pairs that share the same class as a "
        "function of their distance, for (a) the four crop classes and (b) all eight classes. The bold line is the mean "
        "of the six season instances (2022-2023, cool / hot / wet; thin lines), with its value printed at each distance; "
        "the dotted line is the value for random pairs. Dashed lines mark the 320 m gap left between training, validation "
        "and test areas and the 5 km block size. Similarity falls steeply over the first ~300 m (field scale) and only "
        "slowly beyond it (regional pattern).\n")
    print(out / "fig_spatial_dependence.png")
    print(mean.assign(p=lambda x: (100 * x.p_same).round(1))[["scope", "lag_m", "p"]].pivot(index="lag_m", columns="scope"))


if __name__ == "__main__":
    main()
