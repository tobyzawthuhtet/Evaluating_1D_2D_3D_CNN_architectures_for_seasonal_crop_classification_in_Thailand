#!/usr/bin/env python
"""Stage 18b - confusion matrices of the frozen-encoder + Random Forest experiment (stage 18).

    python scripts/18b_transfer_confusion.py                    # n = 100 and 5000 per class, all seasons

Refits the stage-18 Random Forest for draw 0 (same sample draw and seed as outputs/transfer_rf/results.csv, so OA and
macro-F1 match that row) on the cached features (outputs/transfer_rf/features) for: raw time series, frozen 3D CNN and
frozen 3D CNN + DoY, at the --sizes given. The end-to-end Experiment A 3D CNN / 3D CNN + DoY test confusion matrices
(outputs/results/test/<run_id>.json) are shown alongside as the reference.

Outputs: outputs/transfer_rf/confusion/<season>_<features>_n<n>.csv (counts, rows = reference, columns = predicted)
         outputs/transfer_rf/figures/confusion_<season>.png (row-normalised: recall per reference class, %)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.common.config import ensure_dir, load_config, resolve
from src.evaluation.metrics import classification_metrics

spec = importlib.util.spec_from_file_location("transfer", Path(__file__).parent / "18_transfer_rf.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)

FEATS = ["raw", "cnn3d", "cnn3d_doy"]
E2E = {"cnn3d": "End-to-end 3D CNN", "cnn3d_doy": "End-to-end 3D CNN + DoY"}
SHORT = {"Cassava": "Cassava", "Corn": "Corn", "Paddy": "Paddy", "Sugarcane": "Sugarcane", "Water": "Water",
         "Trees": "Trees", "Built Area": "Built", "Unknown Crops": "Unknown"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seasons", nargs="+", default=["cool", "hot", "wet"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[100, 5000])
    ap.add_argument("--trees", type=int, default=500)
    ap.add_argument("--n-jobs", type=int, default=16)
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.ensemble import RandomForestClassifier

    from src.features.store import ProcessedStore

    cfg = load_config()
    T_full = cfg["preprocessing"]["temporal"]["timesteps"]
    fdir = resolve(f"{tr.OUT}/features")
    cdir, gdir = ensure_dir(f"{tr.OUT}/confusion"), ensure_dir(f"{tr.OUT}/figures")
    res = pd.read_csv(resolve(f"{tr.OUT}/results.csv"))
    rows = []
    for season in args.seasons:
        T = T_full[season]
        store = ProcessedStore(season, cfg["preprocessing"]["smoothing"], log=lambda *_: None)
        names = store.class_names
        yv, yt = store.labels("val"), store.labels("test")
        panels = {}                                              # (row, col) -> (cm, title)
        for i, n in enumerate(args.sizes):
            idx = tr.draw(yv, n, seed=1000 * 0 + n)              # draw 0, exactly as stage 18
            for j, feat in enumerate(FEATS):
                Fv, Ft = np.load(fdir / f"{season}_val_{feat}.npy", mmap_mode="r"), np.load(fdir / f"{season}_test_{feat}.npy")
                rf = RandomForestClassifier(n_estimators=args.trees, max_features="sqrt", class_weight="balanced_subsample",
                                            n_jobs=args.n_jobs, random_state=0).fit(np.asarray(Fv)[idx], yv[idx])
                m = classification_metrics(yt, rf.predict(Ft), names)
                cm = np.asarray(m["confusion_matrix"])
                pd.DataFrame(cm, index=names, columns=names).to_csv(cdir / f"{season}_{feat}_n{n}.csv")
                ref = res[res.key == f"{season}|{feat}|{n}|0"]
                rows.append({"season": season, "features": feat, "n_per_class": n, "oa": m["overall_accuracy"],
                             "macro_f1": m["macro_f1"], "oa_stage18_draw0": ref.overall_accuracy.iloc[0] if len(ref) else None})
                panels[(i, j)] = (cm, f"{tr.LABEL[feat]}, {n:,}/class\nOA {100 * m['overall_accuracy']:.1f} · "
                                      f"macro-F1 {100 * m['macro_f1']:.1f}")
                print(f"{season} {feat} n={n}: OA {m['overall_accuracy']:.4f} (stage 18 draw 0: "
                      f"{rows[-1]['oa_stage18_draw0']})", flush=True)
        for i, model in enumerate(("cnn3d", "cnn3d_doy")):
            r = json.loads(resolve(f"outputs/results/test/A_{model}_{season}_T{T}_NESNVVVH_vreg_s42.json").read_text())
            panels[(i, 3)] = (np.asarray(r["confusion_matrix"]),
                              f"{E2E[model]}, full training set\nOA {100 * r['overall_accuracy']:.1f} · "
                              f"macro-F1 {100 * r['macro_f1']:.1f}")

        nr = max(len(args.sizes), 2)
        fig, axes = plt.subplots(nr, 4, figsize=(19, 4.7 * nr), squeeze=False)
        lab = [SHORT.get(c, c) for c in names]
        for (i, j), (cm, title) in panels.items():
            ax = axes[i, j]
            rn = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
            ax.imshow(rn, cmap="Blues", vmin=0, vmax=100)
            for a in range(len(names)):
                for b in range(len(names)):
                    if rn[a, b] >= 0.5:
                        ax.text(b, a, f"{rn[a, b]:.0f}", ha="center", va="center", fontsize=7.5,
                                color="white" if rn[a, b] > 55 else "black", fontweight="bold" if a == b else "normal")
            ax.set_xticks(range(len(names)), lab, rotation=45, ha="right", fontsize=8)
            ax.set_yticks(range(len(names)), lab, fontsize=8)
            ax.set_title(title, fontsize=9)
            if j == 0:
                ax.set_ylabel("reference class", fontsize=9)
            ax.set_xlabel("predicted class", fontsize=8)
        for i in range(nr):
            for j in range(4):
                if (i, j) not in panels:
                    axes[i, j].axis("off")
        fig.suptitle(f"{season} season - test confusion matrices, % of each reference class (rows sum to 100; diagonal = "
                     "recall). Random Forest trained on validation-block samples (draw 0).", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(gdir / f"confusion_{season}.png", dpi=150)
        plt.close(fig)
    pd.DataFrame(rows).round(4).to_csv(cdir / "check_vs_stage18.csv", index=False)


if __name__ == "__main__":
    main()
