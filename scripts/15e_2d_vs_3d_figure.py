#!/usr/bin/env python
"""Publication figure: 2D CNN vs 3D CNN across the three seasons (Experiment A, held-out TEST set, stage 11).

    python scripts/15e_2d_vs_3d_figure.py

(a) overall accuracy and (b) macro-F1 per season; (c-e) per-class F1 per season. Grouped bars, value labels,
fixed architecture colours of scripts/15c_learning_curves_figure.py. Test scores are reported only; model
selection used validation. Outputs: outputs/figures/performance/fig_2d_vs_3d.{pdf,png} (600 dpi), caption.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.config import ensure_dir, load_config, resolve
from src.labels.harmonize_classes import class_tables

FONT, INK, INK2, GRID, MM = "Nimbus Sans", "#1a1a1a", "#555555", "#e6e6e6", 1 / 25.4
MODELS = [("cnn2d", "2D CNN", "#009E73"), ("cnn3d", "3D CNN", "#0072B2")]
SEASONS = ["cool", "hot", "wet"]


def bars(ax, groups, values, labels_fmt="{:.1f}", ylim=None):
    """values: {model: [v per group]}; grouped bars with value labels."""
    x = np.arange(len(groups))
    w = 0.38
    for i, (m, name, col) in enumerate(MODELS):
        v = np.array(values[m])
        b = ax.bar(x + (i - 0.5) * w, v, w, color=col, label=name, zorder=3)
        for r, val in zip(b, v):
            ax.text(r.get_x() + r.get_width() / 2, val, labels_fmt.format(val), ha="center", va="bottom",
                    fontsize=5.2, color=INK, rotation=90 if len(groups) > 4 else 0)
    ax.set_xticks(x, groups)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.tick_params(length=2, width=0.5, pad=1.5)


def main() -> None:
    cfg = load_config()
    T = cfg["preprocessing"]["temporal"]["timesteps"]
    names = class_tables(cfg["labels"]).name.tolist()
    t = pd.read_csv(resolve("outputs/results/test_metrics.csv"))
    t = t[(t.experiment == "A")].drop_duplicates("run_id", keep="last").set_index(["model", "season"])

    plt.rcParams.update({"font.family": FONT, "font.size": 6.5, "axes.titlesize": 7, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "axes.linewidth": 0.5, "axes.edgecolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(180 * MM, 120 * MM))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.1], hspace=0.55, wspace=0.9,
                          left=0.08, right=0.99, top=0.88, bottom=0.12)
    seas_lab = [f"{s.capitalize()}\n(T = {T[s]})" for s in SEASONS]
    ax = fig.add_subplot(gs[0, 0:3])
    bars(ax, seas_lab, {m: [100 * t.loc[(m, s), "overall_accuracy"] for s in SEASONS] for m, *_ in MODELS},
         ylim=(70, 92))
    ax.set_ylabel("Test overall accuracy (%)", fontsize=7)
    ax.text(-0.12, 1.06, "a", transform=ax.transAxes, fontsize=9, fontweight="bold")
    ax = fig.add_subplot(gs[0, 3:6])
    bars(ax, seas_lab, {m: [t.loc[(m, s), "macro_f1"] for s in SEASONS] for m, *_ in MODELS}, "{:.3f}",
         ylim=(0.70, 0.90))
    ax.set_ylabel("Test macro-F1", fontsize=7)
    ax.text(-0.12, 1.06, "b", transform=ax.transAxes, fontsize=9, fontweight="bold")
    short = [n.replace("Built Area", "Built\nArea").replace("Sugarcane", "Sugar-\ncane") for n in names]
    for j, s in enumerate(SEASONS):
        ax = fig.add_subplot(gs[1, 2 * j:2 * j + 2])
        bars(ax, short, {m: [t.loc[(m, s), f"f1_{n.replace(' ', '_')}"] for n in names] for m, *_ in MODELS},
             "{:.2f}", ylim=(0.0, 1.12))
        ax.set_title(f"{s.capitalize()} season (T = {T[s]})", fontweight="bold", pad=3)
        ax.tick_params(axis="x", labelsize=5.2)
        if j == 0:
            ax.set_ylabel("Test F1 per class", fontsize=7)
            ax.text(-0.2, 1.08, "c", transform=ax.transAxes, fontsize=9, fontweight="bold")
    h, lab = fig.axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.53, 0.995), fontsize=7)

    out = ensure_dir("outputs/figures/performance") / "fig_2d_vs_3d"
    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}.png", dpi=600)
    rows = []
    for s in SEASONS:
        a, b = t.loc[("cnn2d", s)], t.loc[("cnn3d", s)]
        rows.append(f"{s}: OA 2D {100 * a.overall_accuracy:.1f} % vs 3D {100 * b.overall_accuracy:.1f} % "
                    f"({100 * (a.overall_accuracy - b.overall_accuracy):+.1f} pp); macro-F1 {a.macro_f1:.3f} vs "
                    f"{b.macro_f1:.3f}; Corn F1 {a.f1_Corn:.3f} vs {b.f1_Corn:.3f}")
    Path(f"{out}_caption.txt").write_text(
        "2D CNN vs 3D CNN on the held-out test blocks (Experiment A, 7 classes, stride-8 training patches, "
        "class-weighted training, full season, all 6 bands): (a) overall accuracy and (b) macro-F1 per season; "
        "(c) F1 of each class per season. Test scores are reported once after model selection on validation; "
        "single seed (42), so no confidence intervals.\n\n" + "\n".join(rows) + "\n")
    print(f"{out}.pdf\n{out}.png")


if __name__ == "__main__":
    main()
