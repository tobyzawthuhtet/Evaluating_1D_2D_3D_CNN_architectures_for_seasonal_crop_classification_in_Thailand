#!/usr/bin/env python
"""Publication figure: training curves of the Experiment A networks (models/<run_id>/history.json, stage 09).

    python scripts/15b_training_curves_figure.py

Grid of 5 networks (rows) x 3 seasons (columns). Left axis = loss (training, validation); right axis = validation
overall accuracy (%); x = epoch. The trainer logs only the training loss per epoch (no training accuracy), so the
accuracy curve is the validation one. Dotted vertical = selected epoch (best validation macro-F1, the checkpoint used
for testing); training stopped 5 epochs later (patience 5) unless the max of 100 was reached. The Random Forest has no
epochs and is not shown.
Outputs: outputs/figures/performance/fig_training_curves_expA.pdf / .png (600 dpi), caption.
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
from matplotlib.lines import Line2D

from src.common.config import load_config, resolve

FONT, INK, INK2, GRID, MM = "Nimbus Sans", "#1a1a1a", "#555555", "#e6e6e6", 1 / 25.4
LOSS_TR, LOSS_VA, ACC = "#1a1a1a", "#8a8a8a", "#2a78d6"
SEASONS = ["cool", "hot", "wet"]
# 7-class stride-8 restart: Experiment A trains the base 3D CNNs (no _vreg); run ids end in _cw (class weighting)
MODELS = [("cnn1d", "", "1D CNN"), ("cnn1d_lstm", "", "1D CNN-LSTM"), ("cnn2d", "", "2D CNN"),
          ("cnn3d", "", "3D CNN"), ("cnn3d_doy", "", "3D CNN + DoY")]


def main() -> None:
    cfg = load_config()
    T = cfg["preprocessing"]["temporal"]["timesteps"]
    cw = "_cw" if cfg["experiments"]["training"].get("class_weighting") else ""
    hist = {(m, s): json.loads(resolve(f"models/A_{m}_{s}_T{T[s]}_NESNVVVH{v}{cw}_s42/history.json").read_text())
            for m, v, _ in MODELS for s in SEASONS}
    losses = [r[k] for h in hist.values() for r in h for k in ("train_loss", "val_loss")]
    accs = [100 * r["val_overall_accuracy"] for h in hist.values() for r in h]
    lmin, lmax = np.floor(min(losses) * 10) / 10 - 0.05, np.ceil(max(losses) * 10) / 10 + 0.05
    amin, amax = 5 * np.floor(min(accs) / 5) - 2, 5 * np.ceil(max(accs) / 5) + 2
    emax = {s: max(len(hist[(m, s)]) for m, _, _ in MODELS) for s in SEASONS}

    plt.rcParams.update({"font.family": FONT, "font.size": 6.5, "axes.titlesize": 7, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "axes.linewidth": 0.5, "axes.edgecolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(len(MODELS), 3, figsize=(180 * MM, 215 * MM), sharex="col", sharey=True)
    fig.subplots_adjust(left=0.1, right=0.9, top=0.94, bottom=0.06, wspace=0.18, hspace=0.22)
    for i, (m, _, name) in enumerate(MODELS):
        for j, s in enumerate(SEASONS):
            h, ax = hist[(m, s)], axes[i, j]
            ep = np.arange(1, len(h) + 1)
            f1 = np.array([r["val_macro_f1"] for r in h])
            acc = 100 * np.array([r["val_overall_accuracy"] for r in h])
            best = int(np.argmax(f1))
            ax.plot(ep, [r["train_loss"] for r in h], color=LOSS_TR, lw=1.2, marker="o", ms=2.2, zorder=3)
            ax.plot(ep, [r["val_loss"] for r in h], color=LOSS_VA, lw=1.2, ls=(0, (3, 1.5)), marker="o", ms=2.2,
                    zorder=3)
            ax.axvline(best + 1, color=INK2, lw=0.7, ls=":", zorder=1)
            ax.set_ylim(lmin, lmax)
            ax.set_yticks(np.arange(np.ceil(lmin * 10) / 10, lmax, 0.2).round(1))
            ax.set_xlim(0.5, emax[s] + 0.5)
            ax.grid(axis="y", color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            ax.tick_params(length=2, width=0.5, pad=1.5)
            ax2 = ax.twinx()
            ax2.plot(ep, acc, color=ACC, lw=1.4, marker="o", ms=2.4, markeredgecolor="white", markeredgewidth=0.4,
                     zorder=4)
            ax2.annotate(f"{acc[best]:.1f} %", (best + 1, acc[best]), xytext=(3, 4), textcoords="offset points",
                         fontsize=5.8, color=INK, ha="left", va="bottom",
                         bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
            ax2.set_ylim(amin, amax)
            ax2.set_yticks(np.arange(amin + 2, amax - 1, 5))
            ax2.spines["right"].set_color(ACC)
            ax2.spines["top"].set_visible(False)
            ax2.tick_params(axis="y", colors=ACC, length=2, width=0.5, pad=1.5, labelright=(j == 2))
            ax.text(0.97, 0.53, f"best epoch {best + 1} of {len(h)}", transform=ax.transAxes, ha="right",
                    va="center", fontsize=5.8, color=INK2,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"), zorder=5)
            if i == 0:
                ax.set_title(f"{s.capitalize()} season (T = {T[s]})", fontweight="bold", pad=4)
            if j == 0:
                ax.set_ylabel(name, fontsize=7, fontweight="bold", labelpad=4)
            if i == len(MODELS) - 1:
                ax.set_xlabel("Epoch")
                ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=6, integer=True, min_n_ticks=4))
    fig.text(0.015, 0.5, "Loss (cross-entropy)", rotation=90, va="center", fontsize=7, color=INK)
    fig.text(0.975, 0.5, "Validation overall accuracy (%)", rotation=90, va="center", fontsize=7, color=ACC)
    handles = [Line2D([], [], color=LOSS_TR, lw=1.2, marker="o", ms=2.2),
               Line2D([], [], color=LOSS_VA, lw=1.2, ls=(0, (3, 1.5)), marker="o", ms=2.2),
               Line2D([], [], color=ACC, lw=1.4, marker="o", ms=2.4),
               Line2D([], [], color=INK2, lw=0.7, ls=":")]
    labels = ["Training loss (left)", "Validation loss (left)", "Validation overall accuracy (right)",
              "Selected epoch (best validation macro-F1)"]
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.995),
               handlelength=2.2, columnspacing=1.4, fontsize=6.5)
    out = resolve("outputs/figures/performance/fig_training_curves_expA")
    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}.png", dpi=600)
    Path(f"{out}_caption.txt").write_text(
        "Training curves of the Experiment A networks (rows) for each season (columns), 7-class schema, stride-8 training "
        "patches. Left axis: class-weighted cross-entropy loss on the training set (solid black) and unweighted "
        "cross-entropy on the validation blocks (dashed grey; levels not comparable); right axis: overall accuracy on "
        "the validation blocks (blue, %). The dotted line marks the selected epoch (highest validation macro-F1), whose "
        "weights were used for testing, with its validation accuracy printed; training stopped after 5 further epochs "
        "without improvement. Per-epoch training accuracy was not recorded. AdamW, learning rate 1e-3, weight decay "
        "1e-4, batch 64, seed 42.\n")
    print(f"{out}.pdf\n{out}.png")
    for (m, s), h in hist.items():
        print(m, s, len(h), int(np.argmax([r["val_macro_f1"] for r in h])) + 1)


if __name__ == "__main__":
    main()
