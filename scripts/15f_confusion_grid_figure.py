#!/usr/bin/env python
"""Publication figure: test confusion matrices of all Experiment A models x seasons (stage 11 results).

    python scripts/15f_confusion_grid_figure.py

3 rows (cool, hot, wet) x 6 columns (models); each matrix row-normalised (rows = reference class, so the diagonal
is the recall), values in %, one shared colour scale. Source: outputs/results/test/A_*.json (confusion_matrix).
Outputs: outputs/figures/performance/fig_confusion_grid_expA.{pdf,png} (600 dpi), caption.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.common.config import ensure_dir, load_config, resolve

FONT, INK2, MM = "Nimbus Sans", "#555555", 1 / 25.4
SEASONS = ["cool", "hot", "wet"]
MODELS = [("cnn1d", "1D CNN"), ("cnn1d_lstm", "1D CNN-LSTM"), ("cnn2d", "2D CNN"), ("cnn3d", "3D CNN"),
          ("cnn3d_doy", "3D CNN + DoY"), ("random_forest", "Random Forest")]


def main() -> None:
    cfg = load_config()
    T = cfg["preprocessing"]["temporal"]["timesteps"]
    cw = "_cw" if cfg["experiments"]["training"].get("class_weighting") else ""
    plt.rcParams.update({"font.family": FONT, "font.size": 6, "axes.linewidth": 0.4, "pdf.fonttype": 42,
                         "xtick.labelsize": 4.6, "ytick.labelsize": 4.6, "xtick.color": INK2, "ytick.color": INK2})
    fig, axs = plt.subplots(3, 6, figsize=(180 * MM, 118 * MM))
    fig.subplots_adjust(left=0.115, right=0.93, top=0.93, bottom=0.135, wspace=0.12, hspace=0.24)
    lines = []
    for i, s in enumerate(SEASONS):
        for j, (m, name) in enumerate(MODELS):
            d = json.loads(resolve(f"outputs/results/test/A_{m}_{s}_T{T[s]}_NESNVVVH{cw}_s42.json").read_text())
            names = list(d["per_class"])
            cm = np.asarray(d["confusion_matrix"], float)
            rn = cm / np.maximum(cm.sum(1, keepdims=True), 1)          # fractions 0-1 (rows sum to 1)
            ax = axs[i, j]
            im = ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
            for a in range(len(names)):
                for b in range(len(names)):
                    ax.text(b, a, f"{rn[a, b]:.2f}", ha="center", va="center", fontsize=2.9,
                            color="white" if rn[a, b] > 0.55 else "#222222")
            lab = names                                               # full land-cover names
            ax.set_xticks(range(len(names)), lab if i == 2 else [""] * len(names), rotation=90)
            ax.set_yticks(range(len(names)), lab if j == 0 else [""] * len(names))
            ax.tick_params(length=1.2, width=0.3, pad=1)
            ax.set_title(f"{name}\nOA {d['overall_accuracy']:.3f}  F1 {d['macro_f1']:.3f}", fontsize=5.2, pad=2)
            if j == 0:
                ax.text(-0.62, 0.5, f"{s.capitalize()} (T = {T[s]})", transform=ax.transAxes, rotation=90,
                        ha="center", va="center", fontsize=7, fontweight="bold")
            lines.append(f"{s} {name}: OA {d['overall_accuracy']:.3f}, macro-F1 {d['macro_f1']:.3f}, "
                         f"n = {int(cm.sum()):,}")
    cax = fig.add_axes([0.945, 0.2, 0.012, 0.6])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("fraction of reference class (row-normalised)", fontsize=5.5)
    cb.ax.tick_params(labelsize=5, length=1.5, width=0.3)
    fig.text(0.5, 0.006, "rows = reference class, columns = predicted class (test blocks)", ha="center", fontsize=5.5,
             color=INK2)
    out = ensure_dir("outputs/figures/performance") / "fig_confusion_grid_expA"
    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}.png", dpi=600)
    Path(f"{out}_caption.txt").write_text(
        "Test confusion matrices of the Experiment A models (columns) for each season (rows), 7-class schema. Each row "
        "is normalised so that it sums to 1 (fractions of the reference class), so the diagonal is the class recall and "
        "off-diagonal cells show where a class is confused; all values are printed with two decimals. Test blocks were "
        "evaluated once after model selection on validation.\n\n"
        + "\n".join(lines) + "\n")
    print(f"{out}.pdf\n{out}.png")


if __name__ == "__main__":
    main()
