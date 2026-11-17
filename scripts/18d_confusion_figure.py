#!/usr/bin/env python
"""Stage 18d - publication figure: test confusion matrices (% of each reference class) of the frozen-encoder +
Random Forest experiment, next to the end-to-end network.

    python scripts/18d_confusion_figure.py [--n 100|5000]

Rows = seasons; columns = Random Forest on the raw time series, on frozen 3D CNN features and on frozen 3D CNN + DoY
features (n samples per class from the validation blocks, draw 0; counts from scripts/18b_transfer_confusion.py), and
the end-to-end 3D CNN trained on the full training set (stage 11). Each row of a matrix is normalised to 100 %.
Outputs: outputs/transfer_rf/figures/fig_confusion_n<n>.pdf / .png (600 dpi) and a draft caption (_caption.txt).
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

from src.common.config import load_config, resolve
from src.evaluation.metrics import classification_metrics  # noqa: F401  (same metric definitions as stage 11)

FONT, INK, INK2, MM = "Nimbus Sans", "#1a1a1a", "#555555", 1 / 25.4
SEASONS = ["cool", "hot", "wet"]
COLS = [("raw", "Raw time series"), ("cnn3d", "Frozen 3D CNN"), ("cnn3d_doy", "Frozen 3D CNN + DoY"),
        ("e2e", "End-to-end 3D CNN")]
SHORT = {"Built Area": "Built", "Unknown Crops": "Unknown"}
CMAP = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cde2fb", "#6da7ec", "#2a78d6", "#0d366b"])


def scores(cm: np.ndarray) -> tuple[float, float]:
    tp = np.diag(cm).astype(float)
    p, r = tp / np.maximum(cm.sum(0), 1), tp / np.maximum(cm.sum(1), 1)
    f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0)
    return 100 * tp.sum() / cm.sum(), 100 * f1.mean()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    n = args.n
    T = load_config()["preprocessing"]["temporal"]["timesteps"]
    cdir = resolve("outputs/transfer_rf/confusion")

    plt.rcParams.update({"font.family": FONT, "font.size": 6.5, "axes.titlesize": 7, "xtick.labelsize": 5.8,
                         "ytick.labelsize": 5.8, "axes.linewidth": 0.5, "pdf.fonttype": 42,
                         "savefig.facecolor": "white", "figure.facecolor": "white"})
    fig, axes = plt.subplots(3, 4, figsize=(180 * MM, 150 * MM))
    fig.subplots_adjust(left=0.125, right=0.9, top=0.885, bottom=0.115, wspace=0.1, hspace=0.3)
    names = None
    for i, s in enumerate(SEASONS):
        for j, (key, title) in enumerate(COLS):
            ax = axes[i, j]
            if key == "e2e":
                r = json.loads(resolve(f"outputs/results/test/A_cnn3d_{s}_T{T[s]}_NESNVVVH_vreg_s42.json").read_text())
                cm = np.asarray(r["confusion_matrix"])
            else:
                df = pd.read_csv(cdir / f"{s}_{key}_n{n}.csv", index_col=0)
                names, cm = list(df.index), df.values
            oa, f1 = scores(cm)
            pct = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
            im = ax.imshow(pct, cmap=CMAP, vmin=0, vmax=100)
            for a in range(pct.shape[0]):
                for b in range(pct.shape[1]):
                    v = pct[a, b]
                    if v >= 1:
                        ax.text(b, a, f"{v:.0f}", ha="center", va="center", fontsize=4.8 if a != b else 5.2,
                                color="white" if v > 55 else INK, fontweight="bold" if a == b else "normal")
            lab = [SHORT.get(c, c) for c in names]
            ax.set_xticks(range(len(lab)), lab if i == 2 else [], rotation=55, ha="right", rotation_mode="anchor")
            ax.set_yticks(range(len(lab)), lab if j == 0 else [])
            ax.tick_params(length=0, pad=1.5)
            for sp in ax.spines.values():
                sp.set_color("#bbbbbb")
            ax.set_title(f"OA {oa:.1f} % · macro-F1 {f1:.1f} %", fontsize=6, pad=2.5, color=INK2)
            if i == 0:
                sub = f"Random Forest, {n:,} samples/class" if key != "e2e" else "full training set"
                ax.text(0.5, 1.2, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.2,
                        fontweight="bold")
                ax.text(0.5, 1.115, sub, transform=ax.transAxes, ha="center", va="bottom", fontsize=6.2, color=INK2)
        axes[i, 0].text(-0.5, 0.5, f"{s.capitalize()} season", transform=axes[i, 0].transAxes, rotation=90,
                        ha="center", va="center", fontsize=7.5, fontweight="bold")
    fig.text(0.512, 0.008, "Predicted class", ha="center", fontsize=7)
    fig.text(0.008, 0.5, "Reference class", va="center", rotation=90, fontsize=7)
    cax = fig.add_axes([0.915, 0.3, 0.012, 0.4])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6, length=2, width=0.5)
    cb.set_label("% of reference class", fontsize=6.5)
    out = resolve(f"outputs/transfer_rf/figures/fig_confusion_n{n}")
    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}.png", dpi=600)
    Path(f"{out}_caption.txt").write_text(
        f"Test confusion matrices of the Random Forest trained on {n:,} labelled samples per class (validation blocks) "
        "using the raw pixel time series, frozen 3D CNN features or frozen 3D CNN + DoY features, and of the end-to-end "
        "3D CNN trained on the full training set. Values are the percentage of each reference class (rows) assigned to "
        "each predicted class (columns); each row sums to 100 %, the diagonal is the per-class recall, and values below "
        "1 % are not printed. OA, overall accuracy. Unknown, Unknown Crops (cropland outside surveyed parcels).\n")
    print(f"{out}.pdf\n{out}.png")


if __name__ == "__main__":
    main()
