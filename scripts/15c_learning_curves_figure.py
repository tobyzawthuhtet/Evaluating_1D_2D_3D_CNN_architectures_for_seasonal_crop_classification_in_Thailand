#!/usr/bin/env python
"""Publication figure: training and validation curves of the Experiment A models, compared across models
(models/<run_id>/history.json and val_metrics.json, stage 09). 7-class project, stride-8 training patches,
class-weighted training (run ids end in _cw).

    python scripts/15c_learning_curves_figure.py

Grid of 3 metrics (rows: training loss, validation loss, validation overall accuracy) x 3 seasons (columns); one
line per network, in the fixed architecture colours of scripts/15_performance_figures.py. The ringed marker is the
selected epoch (best validation macro-F1). The Random Forest has no epochs: its validation OA is drawn as a dashed
reference line in row (c). The trainer logs no per-epoch training accuracy, so the training side is the loss only.
Training loss is the class-weighted cross-entropy on (augmented) training batches, validation loss the unweighted
cross-entropy on the validation blocks - compare their shapes, not their levels.
Outputs: outputs/figures/performance/fig_learning_curves_expA.pdf / .png (600 dpi), caption.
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
from matplotlib.ticker import MaxNLocator, MultipleLocator

from src.common.config import ensure_dir, load_config, resolve

FONT, INK, INK2, GRID, MM = "Nimbus Sans", "#1a1a1a", "#555555", "#e6e6e6", 1 / 25.4
SEASONS = ["cool", "hot", "wet"]
# same colours as scripts/15_performance_figures.py (Okabe-Ito, fixed per architecture)
MODELS = [("cnn1d", "1D CNN", "#E69F00"), ("cnn1d_lstm", "1D CNN-LSTM", "#56B4E9"), ("cnn2d", "2D CNN", "#009E73"),
          ("cnn3d", "3D CNN", "#0072B2"), ("cnn3d_doy", "3D CNN + DoY", "#CC79A7")]
RF = ("random_forest", "Random Forest", "#7f7f7f")
# key, label, scale, tick step
ROWS = [("train_loss", "Training loss\n(class-weighted)", 1, 0.1),
        ("val_loss", "Validation loss", 1, 0.1),
        ("val_overall_accuracy", "Validation overall\naccuracy (%)", 100, 5)]


def _lim(vals, step):
    lo, hi = min(vals), max(vals)
    pad = 0.06 * (hi - lo)
    return np.floor((lo - pad) / step * 2) * step / 2, np.ceil((hi + pad) / step * 2) * step / 2


def main() -> None:
    cfg = load_config()
    T = cfg["preprocessing"]["temporal"]["timesteps"]
    cw = "_cw" if cfg["experiments"]["training"].get("class_weighting") else ""
    run = lambda m, s: resolve(f"models/A_{m}_{s}_T{T[s]}_NESNVVVH{cw}_s42")
    hist = {(m, s): json.loads((run(m, s) / "history.json").read_text()) for m, *_ in MODELS for s in SEASONS}
    rf_oa = {s: 100 * json.loads((run(RF[0], s) / "val_metrics.json").read_text())["overall_accuracy"] for s in SEASONS}
    emax = {s: max(len(hist[(m, s)]) for m, *_ in MODELS) for s in SEASONS}

    plt.rcParams.update({"font.family": FONT, "font.size": 6.5, "axes.titlesize": 7, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "axes.linewidth": 0.5, "axes.edgecolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(len(ROWS), 3, figsize=(180 * MM, 140 * MM), sharex="col", sharey="row")
    fig.subplots_adjust(left=0.11, right=0.985, top=0.9, bottom=0.08, wspace=0.08, hspace=0.18)
    for i, (key, ylab, scale, step) in enumerate(ROWS):
        vals = [scale * r[key] for h in hist.values() for r in h]
        if key == "val_overall_accuracy":
            vals += list(rf_oa.values())
        ylim = _lim(vals, step)
        for j, s in enumerate(SEASONS):
            ax = axes[i, j]
            for m, _, col in MODELS:
                h = hist[(m, s)]
                ep = np.arange(1, len(h) + 1)
                y = scale * np.array([r[key] for r in h])
                best = int(np.argmax([r["val_macro_f1"] for r in h]))
                ax.plot(ep, y, color=col, lw=1.3, marker="o", ms=2.0, zorder=3)
                ax.plot(best + 1, y[best], "o", ms=5.5, mfc="white", mec=col, mew=1.2, zorder=4)
            if key == "val_overall_accuracy":
                ax.axhline(rf_oa[s], color=RF[2], lw=1.0, ls=(0, (4, 2)), zorder=2)
            ax.set_ylim(*ylim)
            ax.yaxis.set_major_locator(MultipleLocator(step))
            ax.set_xlim(0.5, emax[s] + 0.5)
            ax.grid(axis="y", color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            ax.tick_params(length=2, width=0.5, pad=1.5)
            if i == 0:
                ax.set_title(f"{s.capitalize()} season (T = {T[s]})", fontweight="bold", pad=4)
            if j == 0:
                ax.set_ylabel(ylab, fontsize=7, labelpad=4)
                ax.text(-0.22, 1.02, "abc"[i], transform=ax.transAxes, fontsize=9, fontweight="bold")
            if i == len(ROWS) - 1:
                ax.set_xlabel("Epoch")
                ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True, min_n_ticks=4))
    handles = [Line2D([], [], color=c, lw=1.3, marker="o", ms=2.0) for *_, c in MODELS] + \
              [Line2D([], [], color=RF[2], lw=1.0, ls=(0, (4, 2))),
               Line2D([], [], ls="none", marker="o", ms=5.5, mfc="white", mec=INK2, mew=1.2)]
    labels = [n for _, n, _ in MODELS] + ["Random Forest (no epochs)", "Selected epoch (best val. macro-F1)"]
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.53, 1.0),
               handlelength=2.0, columnspacing=1.3, fontsize=6.5)
    out = ensure_dir("outputs/figures/performance") / "fig_learning_curves_expA"
    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}.png", dpi=600)
    lines = []
    for s in SEASONS:
        for m, name, _ in MODELS:
            h = hist[(m, s)]
            b = int(np.argmax([r["val_macro_f1"] for r in h]))
            vl = [r["val_loss"] for r in h]
            lines.append(f"{s} {name}: {len(h)} epochs, selected epoch {b + 1} (val OA "
                         f"{100 * h[b]['val_overall_accuracy']:.1f} %, macro-F1 {100 * h[b]['val_macro_f1']:.1f} %), "
                         f"val loss min {min(vl):.3f} (epoch {vl.index(min(vl)) + 1}), final {vl[-1]:.3f}")
        lines.append(f"{s} Random Forest: val OA {rf_oa[s]:.1f} %")
    Path(f"{out}_caption.txt").write_text(
        "Training and validation curves of the Experiment A models for each season (columns), 7-class schema: "
        "(a) class-weighted cross-entropy on the training batches (dihedral augmentation for the 2D / 3D CNNs), "
        "(b) unweighted cross-entropy on the validation blocks, (c) overall accuracy on the validation blocks; the "
        "dashed grey line is the Random Forest (no epochs). Training patches are >= 8 px apart (no shared pixel); "
        "validation blocks are complete. Ringed markers: selected epoch (highest validation macro-F1), whose weights "
        "are used for testing; training stopped after 5 further epochs without improvement. Training and validation "
        "losses differ in weighting, so their levels are not comparable. Per-epoch training accuracy was not "
        "recorded. AdamW, learning rate 1e-3, weight decay 1e-4, batch 64, seed 42.\n\n" + "\n".join(lines) + "\n")
    print(f"{out}.pdf\n{out}.png")


if __name__ == "__main__":
    main()
