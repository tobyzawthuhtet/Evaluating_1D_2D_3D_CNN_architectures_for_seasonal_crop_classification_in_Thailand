#!/usr/bin/env python
"""Stage 19 - why does the validation loss rise while accuracy stays flat? Per-class decomposition of the
validation loss of the Experiment A networks at the selected (best.pt) and the last (last.pt) checkpoint, and the
loss / OA / macro-F1 with the Unknown Crops samples ignored.

    python scripts/19_val_loss_decomposition.py [--seasons cool hot wet]

Only saved checkpoints are scored on the VALIDATION blocks; nothing is trained, the test split is not read.
Per-epoch probabilities were not saved, so the comparison is best epoch vs last epoch (training stopped 5 epochs
after the best, patience 5); the full per-epoch total loss is in models/<run_id>/history.json.

Per run and checkpoint:
* val loss (mean cross-entropy = mean -log p(true class)), OA, macro-F1; checked against history.json;
* per class c: mean loss of the samples labelled c and their share of the total loss;
* change best -> last split by class and by sample group: correct at both checkpoints, wrong at both,
  became wrong, became right (loss can rise with flat accuracy when the wrong-at-both group gets more confident);
* the share of the rise from samples of other classes that are predicted as Unknown Crops at the last checkpoint;
* "Unknown ignored", two ways: (a) samples labelled Unknown Crops dropped (= CrossEntropyLoss(ignore_index=...));
  (b) also the Unknown Crops output removed and the other 7 probabilities renormalised, as if the class did not exist.
Outputs: outputs/diagnostics/val_loss/{summary.csv, per_class.csv, groups.csv, report.md,
         fig_val_loss_decomposition.png/.pdf}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.common.config import ensure_dir, load_config, resolve
from src.evaluation.loader import load_predictor
from src.evaluation.metrics import classification_metrics
from src.features.store import ProcessedStore

OUT = "outputs/diagnostics/val_loss"
UNK = "Unknown Crops"
MODELS = ["cnn1d", "cnn1d_lstm", "cnn2d", "cnn3d", "cnn3d_doy"]
LABEL = {"cnn1d": "1D CNN", "cnn1d_lstm": "1D CNN-LSTM", "cnn2d": "2D CNN", "cnn3d": "3D CNN",
         "cnn3d_doy": "3D CNN + DoY"}
GROUPS = ["correct_both", "wrong_both", "became_wrong", "became_right"]


def nll(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None))


def scores(p: np.ndarray, y: np.ndarray, names: list[str]) -> dict:
    m = classification_metrics(y, p.argmax(1), names)
    return {"loss": float(nll(p, y).mean()), "oa": m["overall_accuracy"], "macro_f1": m["macro_f1"]}


def without_unknown(p: np.ndarray, y: np.ndarray, names: list[str], u: int) -> tuple[dict, dict]:
    keep = y != u
    a = {k + "_unk_ignored": v for k, v in scores(p[keep], y[keep], names).items()}
    others = [k for k in range(len(names)) if k != u]
    q = p[keep][:, others]
    q = q / q.sum(1, keepdims=True)
    remap = {k: i for i, k in enumerate(others)}
    b = {k + "_unk_removed": v
         for k, v in scores(q, np.array([remap[v] for v in y[keep]]), [names[k] for k in others]).items()}
    return a, b


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seasons", nargs="+", default=["cool", "hot", "wet"])
    args = ap.parse_args()

    import torch

    cfg = load_config()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = pd.concat([pd.read_csv(f) for f in sorted(resolve("outputs/results").glob("runs*.csv"))], ignore_index=True)
    runs = runs[(runs.experiment == "A") & runs.model.isin(MODELS) & runs.season.isin(args.seasons)]
    out = ensure_dir(OUT)
    summ, per_class, groups = [], [], []
    for (season, T), grp in runs.groupby(["season", "T_use"]):
        store = ProcessedStore(season, cfg["preprocessing"]["smoothing"], log=lambda *_: None)
        store.ensure(int(T), splits=("train", "val"))
        X, D = store.processed(int(T), "val")
        X = np.asarray(X)
        y = store.labels("val")
        names = store.class_names
        u = names.index(UNK)
        N = len(y)
        print(f"{season} T={T}: {N:,} validation samples, {len(grp)} networks", flush=True)
        for _, row in grp.iterrows():
            hist = json.loads((resolve(row["run_dir"]) / "history.json").read_text())
            P, ep = {}, {}
            for ck in ("best", "last"):
                predict, spec = load_predictor(row, cfg, len(names), dev, checkpoint=f"{ck}.pt")
                P[ck], ep[ck] = predict(X, D).astype(np.float64), int(spec["checkpoint_epoch"])
            r = {"season": season, "model": row["model"], "run_id": row["run_id"], "n_val": N,
                 "best_epoch": ep["best"], "last_epoch": ep["last"]}
            for ck in ("best", "last"):
                s = scores(P[ck], y, names)
                a, b = without_unknown(P[ck], y, names, u)
                r.update({f"{k}_{ck}": v for k, v in {**s, **a, **b}.items()})
                r[f"history_loss_{ck}"] = hist[ep[ck]]["val_loss"]          # consistency check
            L = {ck: nll(P[ck], y) for ck in ("best", "last")}
            ok = {ck: P[ck].argmax(1) == y for ck in ("best", "last")}
            d = L["last"] - L["best"]
            r["delta_loss"] = float(d.mean())
            r["delta_loss_from_unknown_labels"] = float(d[y == u].sum() / N)
            pred_unk = (P["last"].argmax(1) == u) & (y != u)
            r["delta_loss_from_other_classes_predicted_unknown"] = float(d[pred_unk].sum() / N)
            summ.append(r)
            gmask = {"correct_both": ok["best"] & ok["last"], "wrong_both": ~ok["best"] & ~ok["last"],
                     "became_wrong": ok["best"] & ~ok["last"], "became_right": ~ok["best"] & ok["last"]}
            for c, name in enumerate(names):
                mc = y == c
                per_class.append({"season": season, "model": row["model"], "class": name, "n": int(mc.sum()),
                                  "loss_best": float(L["best"][mc].mean()), "loss_last": float(L["last"][mc].mean()),
                                  "share_best": float(L["best"][mc].sum() / L["best"].sum()),
                                  "share_last": float(L["last"][mc].sum() / L["last"].sum()),
                                  "contribution_to_delta": float(d[mc].sum() / N),
                                  "recall_best": float(ok["best"][mc].mean()), "recall_last": float(ok["last"][mc].mean()),
                                  "conf_wrong_best": float(P["best"][mc & ~ok["best"]].max(1).mean()) if (mc & ~ok["best"]).any() else np.nan,
                                  "conf_wrong_last": float(P["last"][mc & ~ok["last"]].max(1).mean()) if (mc & ~ok["last"]).any() else np.nan})
                for g in GROUPS:
                    m = mc & gmask[g]
                    groups.append({"season": season, "model": row["model"], "class": name, "group": g,
                                   "n": int(m.sum()), "contribution_to_delta": float(d[m].sum() / N)})
            print(f"  {row['run_id']}: epochs {ep['best']}->{ep['last']}  loss {r['loss_best']:.4f}->{r['loss_last']:.4f} "
                  f"(history {r['history_loss_best']:.4f}->{r['history_loss_last']:.4f})  "
                  f"Unknown ignored {r['loss_unk_ignored_best']:.4f}->{r['loss_unk_ignored_last']:.4f}", flush=True)
            del P, L
        del X
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    S, C, G = pd.DataFrame(summ), pd.DataFrame(per_class), pd.DataFrame(groups)
    S.to_csv(out / "summary.csv", index=False)
    C.to_csv(out / "per_class.csv", index=False)
    G.to_csv(out / "groups.csv", index=False)
    figure(S, C, cfg, out)
    report(S, C, G, out)
    print(out / "report.md")


def figure(S: pd.DataFrame, C: pd.DataFrame, cfg: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    FONT, INK, INK2, GRID, MM = "Nimbus Sans", "#1a1a1a", "#555555", "#e6e6e6", 1 / 25.4
    colors = {c["name"]: c["color"] for c in cfg["labels"]["classes"]}
    classes = list(dict.fromkeys(C["class"]))
    plt.rcParams.update({"font.family": FONT, "font.size": 6.5, "axes.titlesize": 7, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "axes.linewidth": 0.5, "axes.edgecolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    seasons = [s for s in ("cool", "hot", "wet") if s in set(S.season)]
    fig, axes = plt.subplots(2, len(seasons), figsize=(180 * MM, 120 * MM), sharey="row", squeeze=False)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.12, wspace=0.08, hspace=0.45)
    x = np.arange(len(MODELS))
    for j, s in enumerate(seasons):
        ax = axes[0, j]                                   # (a) change of val loss best -> last, stacked by class
        pos, neg = np.zeros(len(MODELS)), np.zeros(len(MODELS))
        for c in classes:
            v = np.array([C[(C.season == s) & (C.model == m) & (C["class"] == c)].contribution_to_delta.sum()
                          for m in MODELS])
            base = np.where(v >= 0, pos, neg)
            ax.bar(x, v, 0.62, bottom=base, color=colors.get(c, "#999"), edgecolor="white", linewidth=0.4, zorder=3)
            pos, neg = pos + np.clip(v, 0, None), neg + np.clip(v, None, 0)
        tot = [S[(S.season == s) & (S.model == m)].delta_loss.sum() for m in MODELS]
        ax.plot(x, tot, "D", ms=4, color=INK, mfc="white", mew=1.0, zorder=4)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title(f"{s.capitalize()} season", fontweight="bold", pad=4)
        ax.set_xticks(x, [])
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax = axes[1, j]                                   # (b) val loss at best / last, all vs Unknown ignored
        for k, (col, lab, ls) in enumerate((("loss", "all classes", "-"), ("loss_unk_ignored", "Unknown Crops ignored", "--"))):
            for i, m in enumerate(MODELS):
                r = S[(S.season == s) & (S.model == m)]
                if r.empty:
                    continue
                xo = i + (k - 0.5) * 0.3
                ax.plot([xo, xo], [r[f"{col}_best"].iloc[0], r[f"{col}_last"].iloc[0]], color=INK2, lw=0.8, ls=ls, zorder=2)
                ax.plot(xo, r[f"{col}_best"].iloc[0], "o", ms=3.5, color=INK if k == 0 else "white", mec=INK, mew=0.8, zorder=3)
                ax.plot(xo, r[f"{col}_last"].iloc[0], "^", ms=4, color=INK if k == 0 else "white", mec=INK, mew=0.8, zorder=3)
        ax.set_xticks(x, [LABEL[m] for m in MODELS], rotation=35, ha="right", rotation_mode="anchor")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("Change of validation loss,\nselected → last epoch")
    axes[1, 0].set_ylabel("Validation loss")
    for i, t in enumerate("ab"):
        axes[i, 0].text(-0.2, 1.04, t, transform=axes[i, 0].transAxes, fontsize=9, fontweight="bold")
    h1 = [Patch(color=colors.get(c, "#999"), label=c) for c in classes] + \
         [Line2D([], [], ls="none", marker="D", ms=4, mfc="white", mec=INK, label="total change")]
    fig.legend(handles=h1, loc="upper center", ncol=9, frameon=False, bbox_to_anchor=(0.53, 1.0), fontsize=6,
               handlelength=1.2, columnspacing=1.0)
    h2 = [Line2D([], [], ls="none", marker="o", ms=3.5, color=INK, label="selected epoch"),
          Line2D([], [], ls="none", marker="^", ms=4, color=INK, label="last epoch"),
          Line2D([], [], color=INK2, lw=0.8, label="all classes (filled)"),
          Line2D([], [], color=INK2, lw=0.8, ls="--", label="Unknown Crops samples ignored (open)")]
    fig.legend(handles=h2, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.53, 0.955), fontsize=6)
    fig.savefig(out / "fig_val_loss_decomposition.pdf")
    fig.savefig(out / "fig_val_loss_decomposition.png", dpi=600)


def report(S: pd.DataFrame, C: pd.DataFrame, G: pd.DataFrame, out: Path) -> None:
    f = lambda v: f"{v:+.3f}"
    lines = ["# Validation loss: selected vs last checkpoint, per class and with Unknown Crops ignored", "",
             "Generated by scripts/19_val_loss_decomposition.py from best.pt / last.pt on the validation blocks.", "",
             "| season | model | epochs | Δ loss | Δ OA (pp) | Δ macro-F1 (pp) | Δ loss, Unknown ignored | Δ loss, Unknown removed "
             "| from Unknown labels | from others predicted Unknown | history check |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in S.sort_values(["season", "model"]).iterrows():
        chk = max(abs(r.loss_best - r.history_loss_best), abs(r.loss_last - r.history_loss_last))
        lines.append(f"| {r.season} | {LABEL[r.model]} | {r.best_epoch + 1}→{r.last_epoch + 1} | {f(r.delta_loss)} | "
                     f"{100 * (r.oa_last - r.oa_best):+.1f} | {100 * (r.macro_f1_last - r.macro_f1_best):+.1f} | "
                     f"{f(r.loss_unk_ignored_last - r.loss_unk_ignored_best)} | "
                     f"{f(r.loss_unk_removed_last - r.loss_unk_removed_best)} | "
                     f"{f(r.delta_loss_from_unknown_labels)} | {f(r.delta_loss_from_other_classes_predicted_unknown)} | "
                     f"{chk:.4f} |")
    lines += ["", "Δ = last − selected epoch. 'Unknown ignored': samples labelled Unknown Crops dropped. 'Unknown removed': "
              "also its output removed and the other probabilities renormalised. 'history check' = largest |recomputed − "
              "logged| val loss (should be ~0).", "", "## Change of loss by sample group (sum over classes)", "",
              "| season | model | " + " | ".join(GROUPS) + " |", "|---|---|" + "---|" * len(GROUPS)]
    g = G.groupby(["season", "model", "group"]).contribution_to_delta.sum().unstack()
    for (s, m), r in g.iterrows():
        lines.append(f"| {s} | {LABEL[m]} | " + " | ".join(f(r[k]) for k in GROUPS) + " |")
    lines += ["", "## Largest per-class contributions to the rise", ""]
    top = C.sort_values("contribution_to_delta", ascending=False).groupby(["season", "model"]).head(2)
    for _, r in top.sort_values(["season", "model"]).iterrows():
        lines.append(f"- {r.season} {LABEL[r.model]}: {r['class']} {f(r.contribution_to_delta)} (loss {r.loss_best:.2f}→"
                     f"{r.loss_last:.2f}, recall {100 * r.recall_best:.1f}→{100 * r.recall_last:.1f} %, confidence of "
                     f"errors {r.conf_wrong_best:.2f}→{r.conf_wrong_last:.2f})")
    (out / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
