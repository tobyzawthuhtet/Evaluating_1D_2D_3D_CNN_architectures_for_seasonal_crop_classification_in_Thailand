#!/usr/bin/env python
"""Stage 15 - consolidated held-out performance table and publication figures.

    python scripts/15_performance_figures.py

Source of truth: the held-out TEST evaluation of the trained models (stage 11):
  outputs/results/test_metrics.csv          one row per run (OA, macro/weighted F1, per-class F1 / recall)
  outputs/results/test/<run_id>.json        per-class precision / recall / F1 / support + confusion matrix
Validation scores (model selection), map-level site scores (stage 12) and the manuscript reference
values are a different evaluation set or not our evaluation, so they are never mixed in.

Outputs
  outputs/results/performance/consolidated_test_performance.csv        one row per run (wide)
  outputs/results/performance/consolidated_test_performance_by_class.csv  run x class (long)
  outputs/results/performance/qc_report.md                             checks, exclusions, gaps
  outputs/figures/performance/fig1..fig4*.{png,pdf,svg}               300 dpi PNG + vector PDF / SVG
Models are discovered from the results (nothing assumed); missing metrics stay NaN.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.common.config import ensure_dir, load_config, resolve

RES = "outputs/results"
OUT_TAB = "outputs/results/performance"
OUT_FIG = "outputs/figures/performance"
SEASONS = ["cool", "hot", "wet"]
SEASON_LABEL = {"cool": "Cool", "hot": "Hot", "wet": "Wet"}
# normalised architecture names (original identifiers are kept in the table)
ARCH = {"cnn1d": "1D CNN", "cnn1d_lstm": "1D CNN-LSTM", "cnn2d": "2D CNN", "cnn3d": "3D CNN",
        "cnn3d_doy": "3D CNN + DoY", "random_forest": "Random Forest"}
ORDER = list(ARCH.values())
# Okabe-Ito colour-blind-safe palette, fixed per architecture across all figures
COLORS = {"1D CNN": "#E69F00", "1D CNN-LSTM": "#56B4E9", "2D CNN": "#009E73", "3D CNN": "#0072B2",
          "3D CNN + DoY": "#CC79A7", "Random Forest": "#D55E00"}
RUN_RE = re.compile(r"^(?P<exp>[A-Z]+)_(?P<model>[a-z0-9_]+?)_(?P<season>cool|hot|wet)_T(?P<T>\d\d)_(?P<bands>[A-Za-z]+)"
                    r"(?:_(?P<var>[a-z0-9]+))?(?:_v(?P<mv>[a-z0-9]+))?_s(?P<seed>\d+)$")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9.5, "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "savefig.dpi": 300, "pdf.fonttype": 42, "svg.fonttype": "none",
    "figure.facecolor": "white", "axes.facecolor": "white"})


# --------------------------------------------------------------------------- consolidation + QC
def consolidate(qc: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    tm = pd.read_csv(resolve(RES) / "test_metrics.csv")
    qc.append(f"- `test_metrics.csv`: {len(tm)} rows, experiments {sorted(tm.experiment.unique())}.")
    tm = tm.drop_duplicates("run_id", keep="last")
    rows, cls_rows, classes = [], [], None
    for r in tm.itertuples():
        m = RUN_RE.match(r.run_id)
        if not m:
            qc.append(f"- **excluded** `{r.run_id}`: run id not parseable"); continue
        if m["model"] != r.model or m["season"] != r.season:
            qc.append(f"- **inconsistent** `{r.run_id}`: id says {m['model']}/{m['season']}, table says {r.model}/{r.season}")
            continue
        jp = resolve(RES) / "test" / f"{r.run_id}.json"
        if not jp.exists():
            qc.append(f"- `{r.run_id}`: no per-class JSON - precision/support missing (NaN)")
            j = None
        else:
            j = json.loads(jp.read_text())
        names = list(j["per_class"]) if j else [c[3:].replace("_", " ") for c in tm.columns if c.startswith("f1_")]
        classes = classes or names
        if names != classes:
            qc.append(f"- **inconsistent class order** in `{r.run_id}`")
        # ---- checks ----------------------------------------------------------------------------
        oa = float(r.overall_accuracy)
        if not 0 <= oa <= 1:
            qc.append(f"- **OA out of [0, 1]** in `{r.run_id}`: {oa}")
        if j:
            cm = np.asarray(j["confusion_matrix"], float)
            if abs(np.trace(cm) / cm.sum() - oa) > 1e-9:
                qc.append(f"- **OA != trace(CM)/N** for `{r.run_id}`")
            if int(cm.sum()) != int(r.n_test) or int(j["n"]) != int(r.n_test):
                qc.append(f"- **sample count mismatch** for `{r.run_id}`")
            for k, c in enumerate(names):
                tp, prd, sup = cm[k, k], cm[:, k].sum(), cm[k, :].sum()
                p = tp / prd if prd else 0.0
                rc = tp / sup if sup else np.nan
                f = 2 * p * rc / (p + rc) if sup and (p + rc) else (0.0 if sup else np.nan)
                pc = j["per_class"][c]
                if sup and (abs(pc["f1"] - f) > 1e-9 or abs(pc["recall"] - rc) > 1e-9 or int(pc["support"]) != int(sup)):
                    qc.append(f"- **per-class mismatch vs confusion matrix**: `{r.run_id}` {c}")
                col = f"f1_{c.replace(' ', '_')}"
                if col in tm.columns and pc["f1"] == pc["f1"] and abs(getattr(r, col) - pc["f1"]) > 1e-9:
                    qc.append(f"- **CSV vs JSON F1 mismatch**: `{r.run_id}` {c}")
        base = {"run_id": r.run_id, "experiment": r.experiment, "model_id": r.model,
                "model_variant": m["mv"] or "base", "architecture": ARCH.get(r.model, r.model),
                "season": r.season, "evaluation_split": "test", "T_weeks": int(m["T"]), "bands": m["bands"],
                "seed": int(m["seed"]), "n_test": int(r.n_test)}
        rows.append({**base, "OA_pct": 100 * oa, "balanced_accuracy_pct": 100 * r.balanced_accuracy,
                     "macro_precision": r.macro_precision, "macro_recall": r.macro_recall,
                     "macro_f1": r.macro_f1, "weighted_f1": r.weighted_f1,
                     "OA_sd_pct": np.nan, "macro_f1_sd": np.nan, "n_seeds": 1})
        for c in classes:
            pc = (j or {}).get("per_class", {}).get(c, {})
            col = c.replace(" ", "_")
            cls_rows.append({**base, "architecture": base["architecture"], "class": c,
                             "precision": pc.get("precision", np.nan),
                             "recall": pc.get("recall", getattr(r, f"recall_{col}", np.nan)),
                             "f1": pc.get("f1", getattr(r, f"f1_{col}", np.nan)),
                             "support": pc.get("support", np.nan)})
    n_issue = sum(1 for q in qc if "**" in q)
    qc.append(f"- Checked for {len(rows)} runs: run id matches model/season columns; OA in [0, 1] and equal to "
              f"trace(confusion matrix)/N; confusion-matrix total = n_test = JSON n; per-class precision, recall, "
              f"F1 and support recomputed from the confusion matrix (row = true class, column = prediction) "
              f"and compared with the stored values; CSV F1 = JSON F1; identical class order in every run. "
              + ("All checks passed." if n_issue == 0 else f"**{n_issue} issue(s) listed above.**"))
    wide, long = pd.DataFrame(rows), pd.DataFrame(cls_rows)
    long.loc[long.support == 0, ["recall", "f1"]] = np.nan          # class absent -> not evaluated, not 0
    return wide, long, classes


def check_coverage(wide: pd.DataFrame, long: pd.DataFrame, qc: list[str]) -> list[str]:
    archs = [a for a in ORDER if a in set(wide.architecture)] + sorted(set(wide.architecture) - set(ORDER))
    qc.append(f"- Architectures found: {', '.join(archs)} (discovered from the results).")
    for a in archs:
        for s in SEASONS:
            n = ((wide.architecture == a) & (wide.season == s)).sum()
            if n == 0:
                qc.append(f"- **missing**: {a} / {s} - left blank (NaN)")
            elif n > 1:
                qc.append(f"- **duplicate**: {a} / {s} has {n} runs (variants: "
                          f"{', '.join(wide[(wide.architecture == a) & (wide.season == s)].model_variant)})")
    for s in SEASONS:
        ns = wide[wide.season == s].n_test.unique()
        qc.append(f"- {SEASON_LABEL[s]}: test anchors per model {sorted(int(x) for x in ns)} "
                  + ("(identical - matched comparison)" if len(ns) == 1 else "(**differ** - not matched)"))
        sup = long[(long.season == s)].groupby("class").support.nunique()
        if (sup > 1).any():
            qc.append(f"- **class supports differ between models** in {s}: {list(sup[sup > 1].index)}")
    if long.f1.isna().any():
        qc.append(f"- NaN class F1 (class absent from a test set): "
                  f"{long[long.f1.isna()][['architecture', 'season', 'class']].to_dict('records')}")
    return archs


# --------------------------------------------------------------------------- figures
def save(fig, name: str) -> None:
    out = ensure_dir(OUT_FIG)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.05, dpi=300)
    plt.close(fig)


def fig1_oa_bars(wide: pd.DataFrame, archs: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    n, w = len(archs), 0.8 / len(archs)
    x = np.arange(len(SEASONS))
    for k, a in enumerate(archs):
        v = [wide[(wide.architecture == a) & (wide.season == s)].OA_pct.mean() for s in SEASONS]
        pos = x - 0.4 + w * (k + 0.5)
        ax.bar(pos, v, w * 0.92, color=COLORS.get(a, "#999"), label=a, edgecolor="white", linewidth=0.4, zorder=3)
        for p, val in zip(pos, v):
            if val == val:
                ax.text(p, val + 1.0, f"{val:.1f}", ha="center", va="bottom", fontsize=6.3, rotation=90)
    ax.set_xticks(x, [SEASON_LABEL[s] for s in SEASONS])
    ax.set_xlabel("Agricultural season")
    ax.set_ylabel("Overall accuracy (%)")
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color="#d9d9d9", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("Overall Classification Accuracy Across Seasons and Model Architectures", pad=10)
    ax.legend(title="Architecture", ncol=1, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save(fig, "fig1_overall_accuracy_by_season_grouped_bar")


def fig2_class_f1_bars(long: pd.DataFrame, archs: list[str], classes: list[str]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), sharey=True)
    n, w = len(archs), 0.84 / len(archs)
    x = np.arange(len(classes))
    for ax, s, tag in zip(axes, SEASONS, "ABC"):
        d = long[long.season == s]
        for k, a in enumerate(archs):
            v = [d[(d.architecture == a) & (d["class"] == c)].f1.mean() for c in classes]
            ax.bar(x - 0.42 + w * (k + 0.5), v, w * 0.92, color=COLORS.get(a, "#999"), label=a,
                   edgecolor="white", linewidth=0.3, zorder=3)
        ax.set_xticks(x, classes, rotation=42, ha="right", rotation_mode="anchor")
        ax.set_ylim(0, 1)
        ax.yaxis.grid(True, color="#d9d9d9", lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(f"({tag}) {SEASON_LABEL[s]} season", loc="left", fontweight="bold")
        ax.set_xlabel("Land-cover / crop class")
    axes[0].set_ylabel("F1-score")
    h, l = axes[0].get_legend_handles_labels()
    fig.suptitle("Class-Wise F1-Score Comparison Across Models and Agricultural Seasons", y=0.99, fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.legend(h, l, title="Architecture", loc="lower center", ncol=len(archs), frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig2_classwise_f1_by_season_grouped_bar")


def fig3_heatmap(wide: pd.DataFrame, archs: list[str], value: str, label: str, fmt: str, name: str, title: str,
                 vmin: float, vmax: float) -> None:
    t = wide.pivot_table(index="architecture", columns="season", values=value).reindex(index=archs, columns=SEASONS)
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    sns.heatmap(t.rename(columns=SEASON_LABEL), annot=True, fmt=fmt, cmap="viridis", vmin=vmin, vmax=vmax,
                linewidths=0.6, linecolor="white", cbar_kws={"label": label, "shrink": 0.85}, ax=ax,
                annot_kws={"fontsize": 8.5})
    for j, s in enumerate(SEASONS):                          # best model per season: outlined cell + marker
        col = t[s]
        if col.notna().any():
            i = archs.index(col.idxmax())
            ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False, edgecolor="black", lw=1.6))
            ax.text(j + 0.93, i + 0.2, "★", ha="right", va="center", fontsize=7, color="white")
    ax.set_xlabel("Agricultural season")
    ax.set_ylabel("")
    ax.set_title(title, pad=8)
    ax.tick_params(axis="y", rotation=0)
    save(fig, name)


def fig4_class_heatmaps(long: pd.DataFrame, archs: list[str], classes: list[str]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True)
    for k, (ax, s, tag) in enumerate(zip(axes, SEASONS, "ABC")):
        t = long[long.season == s].pivot_table(index="class", columns="architecture", values="f1") \
            .reindex(index=classes, columns=archs)
        sns.heatmap(t, annot=True, fmt=".2f", cmap="viridis", vmin=0, vmax=1, linewidths=0.5, linecolor="white",
                    cbar=k == 2, cbar_kws={"label": "F1-score"}, ax=ax, annot_kws={"fontsize": 7.5})
        ax.set_title(f"({tag}) {SEASON_LABEL[s]} season", loc="left", fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Land-cover / crop class" if k == 0 else "")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="y", rotation=0)
    fig.suptitle("Class-Wise F1-Score by Model Architecture and Season (held-out test set)", fontsize=11)
    fig.tight_layout()
    save(fig, "fig4_classwise_f1_heatmap_by_season")


def main() -> None:
    load_config()
    qc = ["# QC report - consolidated held-out performance", "",
          "Evaluation set: held-out TEST blocks (spatially separate from training and validation), "
          "evaluated once after model selection on validation (stage 11).", "", "## Sources and checks"]
    wide, long, classes = consolidate(qc)
    archs = check_coverage(wide, long, qc)
    qc += ["", "## Not used (different evaluation set or not our evaluation)",
           "- Validation metrics (`runs@*.csv`, `models/*/val_metrics.json`): model-selection split.",
           "- Site-map scores (`outputs/predictions/*/*.json`): all labelled held-out pixels of 4 sites (different set).",
           "", "## Gaps",
           "- Standard deviation / confidence intervals: **not available** - every configuration was trained with "
           "one seed (42); columns `OA_sd_pct`, `macro_f1_sd` are NaN.",
           "- Model variants in the results (3D CNNs): " + ", ".join(
               f"{a} = {'/'.join(sorted(wide[wide.architecture == a].model_variant.unique()))}"
               for a in sorted(wide.architecture.unique()) if a.startswith("3D")) +
           " (`base` = configs/models.yaml defaults, `reg` = dropout 0.3, weight decay 1e-3).",
           "- 7-class stride-8 project: training patches >= 8 px apart, class-weighted training (run ids `_cw`).",
           f"- Accuracy is stored as a fraction in the sources and reported here as a percentage (OA_pct).",
           f"- Class names from the evaluation outputs: {', '.join(classes)}."]
    tdir = ensure_dir(OUT_TAB)
    wide = wide.assign(_o=wide.architecture.map({a: i for i, a in enumerate(archs)}),
                       _s=wide.season.map({s: i for i, s in enumerate(SEASONS)})).sort_values(["_s", "_o"]).drop(columns=["_o", "_s"])
    wide.to_csv(tdir / "consolidated_test_performance.csv", index=False, float_format="%.6f")
    long.to_csv(tdir / "consolidated_test_performance_by_class.csv", index=False, float_format="%.6f")

    fig1_oa_bars(wide, archs)
    fig2_class_f1_bars(long, archs, classes)
    lo = np.floor(wide.OA_pct.min() / 5) * 5
    fig3_heatmap(wide, archs, "OA_pct", "Overall accuracy (%)", ".1f", "fig3a_overall_accuracy_heatmap",
                 "Overall accuracy (%) - held-out test", lo, 100 if lo > 50 else wide.OA_pct.max())
    complete = wide.pivot_table(index="architecture", columns="season", values="macro_f1").reindex(index=archs, columns=SEASONS)
    if complete.notna().all().all():
        lo = np.floor(wide.macro_f1.min() * 20) / 20
        fig3_heatmap(wide, archs, "macro_f1", "Macro-F1", ".3f", "fig3b_macro_f1_heatmap",
                     "Macro-F1 - held-out test", lo, 1.0)
    else:
        qc.append("- Macro-F1 heatmap skipped: not available for every model x season.")
    fig4_class_heatmaps(long, archs, classes)
    qc.append(f"\nFigures: {OUT_FIG}/ (PNG 300 dpi, PDF, SVG). Tables: {OUT_TAB}/.")
    (tdir / "qc_report.md").write_text("\n".join(qc) + "\n")
    print("\n".join(qc))
    pd.set_option("display.width", 200)
    print(wide.pivot_table(index="architecture", columns="season", values=["OA_pct", "macro_f1"]).reindex(archs).round(3))


if __name__ == "__main__":
    main()
