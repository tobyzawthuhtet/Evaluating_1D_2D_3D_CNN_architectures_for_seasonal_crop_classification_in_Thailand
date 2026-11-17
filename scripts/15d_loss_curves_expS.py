#!/usr/bin/env python
"""Figure: training and validation loss of the patch-overlap test (experiment S, training anchors >= 8 px apart,
8x8 patches share no pixel) against the matching Experiment A runs (stride 1), cool season
(models/<run_id>/history.json, stage 09).

    python scripts/15d_loss_curves_expS.py

Rows: training loss, validation loss; columns: 2D CNN, 3D CNN, 3D CNN + DoY (3D CNNs as the "reg" variant, as in S).
Solid = S (stride 8), dashed = A (stride 1). The ringed marker is the selected epoch (best validation macro-F1).
Validation set identical in both; S trains on 142,975 of 382,273 samples.
Outputs: outputs/figures/performance/fig_loss_curves_expS.pdf / .png (600 dpi), caption.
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
from matplotlib.ticker import MaxNLocator

from src.common.config import ensure_dir, load_config, resolve

FONT, INK, INK2, GRID, MM = "Nimbus Sans", "#1a1a1a", "#555555", "#e6e6e6", 1 / 25.4
# same colours as scripts/15c_learning_curves_figure.py (Okabe-Ito, fixed per architecture)
MODELS = [("cnn2d", "", "2D CNN", "#009E73"), ("cnn3d", "_vreg", "3D CNN", "#0072B2"),
          ("cnn3d_doy", "_vreg", "3D CNN + DoY", "#CC79A7")]
RUNS = [("A", "", "Stride 1 (Experiment A)", "--"), ("S", "_d8", "Stride 8 (no patch overlap)", "-")]
ROWS = [("train_loss", "Training loss"), ("val_loss", "Validation loss")]


def main() -> None:
    T = load_config()["preprocessing"]["temporal"]["timesteps"]["cool"]
    hist = {(m, e): json.loads(resolve(f"models/{e}_{m}_cool_T{T}_NESNVVVH{v}{d}_s42/history.json").read_text())
            for m, v, _, _ in MODELS for e, d, _, _ in RUNS}
    emax = max(len(h) for h in hist.values())

    plt.rcParams.update({"font.family": FONT, "font.size": 6.5, "axes.titlesize": 7, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "axes.linewidth": 0.5, "axes.edgecolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(len(ROWS), len(MODELS), figsize=(180 * MM, 105 * MM), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.09, right=0.985, top=0.86, bottom=0.11, wspace=0.08, hspace=0.2)
    for i, (key, ylab) in enumerate(ROWS):
        for j, (m, _, name, col) in enumerate(MODELS):
            ax = axes[i, j]
            for e, _, _, ls in RUNS:
                h = hist[(m, e)]
                ep = np.arange(1, len(h) + 1)
                y = np.array([r[key] for r in h])
                best = int(np.argmax([r["val_macro_f1"] for r in h]))
                c = col if e == "S" else INK2
                ax.plot(ep, y, color=c, lw=1.3, ls=ls, marker="o", ms=2.0, zorder=3)
                ax.plot(best + 1, y[best], "o", ms=5.5, mfc="white", mec=c, mew=1.2, zorder=4)
            ax.set_xlim(0.5, emax + 0.5)
            ax.grid(axis="y", color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            ax.tick_params(length=2, width=0.5, pad=1.5)
            if i == 0:
                ax.set_title(name, fontweight="bold", color=col, pad=4)
            if j == 0:
                ax.set_ylabel(ylab, fontsize=7, labelpad=4)
                ax.text(-0.2, 1.02, "ab"[i], transform=ax.transAxes, fontsize=9, fontweight="bold")
            if i == len(ROWS) - 1:
                ax.set_xlabel("Epoch")
                ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True, min_n_ticks=4))
    handles = [Line2D([], [], color=INK, lw=1.3, ls=ls, marker="o", ms=2.0) for *_, ls in RUNS] + \
              [Line2D([], [], ls="none", marker="o", ms=5.5, mfc="white", mec=INK2, mew=1.2)]
    labels = [lab for _, _, lab, _ in RUNS] + ["Selected epoch (best val. macro-F1)"]
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.53, 0.995),
               fontsize=6.5, handlelength=2.6)
    fig.text(0.53, 0.925, f"Cool season (T = {T}), 7 classes; colour = S, grey = A",
             ha="center", fontsize=6, color=INK2)

    out = ensure_dir("outputs/figures/performance")
    for ext, kw in (("pdf", {}), ("png", {"dpi": 600})):
        fig.savefig(out / f"fig_loss_curves_expS.{ext}", **kw)
    rows = []
    for m, _, name, _ in MODELS:
        for e, _, lab, _ in RUNS:
            h = hist[(m, e)]
            vl = [r["val_loss"] for r in h]
            b = int(np.argmax([r["val_macro_f1"] for r in h]))
            rows.append(f"{name}, {lab}: {len(h)} epochs, selected epoch {b + 1} (val macro-F1 "
                        f"{100 * h[b]['val_macro_f1']:.1f} %), val loss min {min(vl):.3f} (epoch {vl.index(min(vl)) + 1}),"
                        f" final {vl[-1]:.3f}")
    (out / "fig_loss_curves_expS_caption.txt").write_text(
        "Training (a) and validation (b) loss per epoch of the patch-overlap test, cool season. Solid coloured lines: "
        "training anchors thinned to >= 8 px apart (8x8 patches share no pixel; 142,975 of 382,273 training samples, "
        "Corn 1,503 of 22,273); dashed grey lines: the matching Experiment A runs with stride-1 anchors. Validation set "
        "identical. Ringed markers: selected epoch (best validation macro-F1); training stops after 5 epochs without "
        "a macro-F1 gain.\n\n" + "\n".join(rows) + "\n")
    print(f"-> {out}/fig_loss_curves_expS.{{pdf,png}}")


if __name__ == "__main__":
    main()
