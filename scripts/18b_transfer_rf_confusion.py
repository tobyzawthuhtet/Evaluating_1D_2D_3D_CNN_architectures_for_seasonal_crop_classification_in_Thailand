#!/usr/bin/env python
"""Stage 18b - test confusion matrices of the transfer-learning Random Forests (stage 18), all seasons.

    python scripts/18b_transfer_rf_confusion.py                       # n = 25 and 5000 per class
    python scripts/18b_transfer_rf_confusion.py --sizes 100 --features cnn3d_doy

Refits the stage-18 RF (same settings, same draw 0 of the validation blocks: seed 1000 * 0 + n, random_state 0)
on the cached features (outputs/transfer_rf/features/) and evaluates it once on all test samples; stage 18 stored
only the scores, not the confusion matrices. The OA of each panel equals the draw-0 row of results.csv.
Figure: rows = seasons, columns = features x n; each matrix row-normalised (fractions 0-1, diagonal = recall).
--replot redraws the figure from confusion.json without refitting.
Outputs: outputs/transfer_rf/confusion.json, figures/confusion_grid.{png,pdf}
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
from sklearn.ensemble import RandomForestClassifier

from src.common.config import ensure_dir, load_config, resolve
from src.evaluation.metrics import classification_metrics
from src.features.store import ProcessedStore

FONT, INK2, MM = "Nimbus Sans", "#555555", 1 / 25.4
OUT = "outputs/transfer_rf"
SEASONS = ["cool", "hot", "wet"]
LABEL = {"raw": "Raw time series", "raw_doy": "Raw + DoY", "random_cnn3d": "Random 3D CNN",
         "cnn3d_doy_img": "Frozen 3D CNN + DoY (image)", "cnn3d_doy": "Frozen 3D CNN + DoY"}


def draw(y: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Same per-class draw as scripts/18_transfer_rf.py."""
    rng = np.random.default_rng(seed)
    idx = [rng.choice(np.flatnonzero(y == c), min(n, int((y == c).sum())), replace=False) for c in np.unique(y)]
    return np.sort(np.concatenate(idx))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", nargs="+", type=int, default=[25, 5000])
    ap.add_argument("--features", nargs="+", default=["raw", "cnn3d_doy"])
    ap.add_argument("--trees", type=int, default=500)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--replot", action="store_true", help="redraw the figure from confusion.json (no refits)")
    args = ap.parse_args()
    cfg = load_config()
    fdir = resolve(f"{OUT}/features")
    combos = [(f, n) for n in args.sizes for f in args.features]
    res = json.loads(resolve(f"{OUT}/confusion.json").read_text()) if args.replot else {}
    for s in [] if args.replot else SEASONS:
        store = ProcessedStore(s, cfg["preprocessing"]["smoothing"])
        names = list(store.class_names)
        yv, yt = store.labels("val"), store.labels("test")
        for f, n in combos:
            idx = draw(yv, n, seed=n)
            rf = RandomForestClassifier(n_estimators=args.trees, max_features="sqrt",
                                        class_weight="balanced_subsample", n_jobs=args.n_jobs, random_state=0)
            rf.fit(np.load(fdir / f"{s}_val_{f}.npy")[idx], yv[idx])
            m = classification_metrics(yt, rf.predict(np.load(fdir / f"{s}_test_{f}.npy")), names)
            res[f"{s}|{f}|{n}"] = {"season": s, "features": f, "n_per_class": n, "n_train": len(idx),
                                   "class_names": names, "overall_accuracy": m["overall_accuracy"],
                                   "macro_f1": m["macro_f1"], "confusion_matrix": np.asarray(m["confusion_matrix"]).tolist()}
            print(f"{s} {f} n={n}: OA {m['overall_accuracy']:.4f}, macro-F1 {m['macro_f1']:.4f}", flush=True)
    if not args.replot:
        (ensure_dir(OUT) / "confusion.json").write_text(json.dumps(res, indent=1))

    plt.rcParams.update({"font.family": FONT, "font.size": 6, "axes.linewidth": 0.4, "pdf.fonttype": 42,
                         "xtick.labelsize": 5, "ytick.labelsize": 5, "xtick.color": INK2, "ytick.color": INK2})
    nc = len(combos)
    fig, axs = plt.subplots(3, nc, figsize=(max(120, 38 * nc) * MM, 125 * MM), squeeze=False)
    fig.subplots_adjust(left=0.15, right=0.91, top=0.92, bottom=0.14, wspace=0.12, hspace=0.26)
    for i, s in enumerate(SEASONS):
        for j, (f, n) in enumerate(combos):
            d = res[f"{s}|{f}|{n}"]
            names = d["class_names"]
            cm = np.asarray(d["confusion_matrix"], float)
            rn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            ax = axs[i, j]
            im = ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
            for a in range(len(names)):
                for b in range(len(names)):
                    ax.text(b, a, f"{rn[a, b]:.2f}", ha="center", va="center", fontsize=3.6,
                            color="white" if rn[a, b] > 0.55 else "#222222")
            ax.set_xticks(range(len(names)), names if i == 2 else [""] * len(names), rotation=90)
            ax.set_yticks(range(len(names)), names if j == 0 else [""] * len(names))
            ax.tick_params(length=1.2, width=0.3, pad=1)
            ax.set_title(f"{LABEL[f]}, n = {n:,}\nOA {d['overall_accuracy']:.3f}  F1 {d['macro_f1']:.3f}",
                         fontsize=5.4, pad=2)
            if j == 0:
                ax.text(-0.6, 0.5, s.capitalize(), transform=ax.transAxes, rotation=90, ha="center",
                        va="center", fontsize=7, fontweight="bold")
    cb = fig.colorbar(im, cax=fig.add_axes([0.93, 0.2, 0.012, 0.6]))
    cb.set_label("fraction of reference class (row-normalised)", fontsize=5.5)
    cb.ax.tick_params(labelsize=5, length=1.5, width=0.3)
    fig.suptitle("Transfer learning: Random Forest on raw vs frozen-encoder features, test confusion matrices",
                 fontsize=7.5)
    fig.text(0.5, 0.008, "rows = reference class, columns = predicted class (test blocks); RF trained on n samples "
             "per class from the validation blocks (draw 0)", ha="center", fontsize=5.3, color=INK2)
    g = ensure_dir(f"{OUT}/figures") / "confusion_grid"
    fig.savefig(f"{g}.pdf")
    fig.savefig(f"{g}.png", dpi=400)
    print(f"{g}.png / .pdf")


if __name__ == "__main__":
    main()
