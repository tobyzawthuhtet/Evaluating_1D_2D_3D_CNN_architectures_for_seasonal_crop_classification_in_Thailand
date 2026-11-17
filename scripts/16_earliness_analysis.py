#!/usr/bin/env python
"""Stage 16 - how early can we classify, and how many bands do we need? (incremental analysis)

    python scripts/16_earliness_analysis.py                 # tolerance 1 pp OA (and 2 pp), test if evaluated
    python scripts/16_earliness_analysis.py --tol 1 2 3 --metric macro_f1

Every INC run is one (band count, week count) pair: bands added in the order NDVI, EVI, SAVI, NDWI, VV, VH;
weeks = the first t weeks of the season. For every season x model:

  optimum          the pair with the best VALIDATION score (selection never uses the test set)
  earliest week    the smallest week count whose best band set scores >= optimum - tol (validation), with the
                   fewest bands reaching it at that week -> "how early" + "how many bands" at that time
  fewest bands     the smallest band count that reaches >= optimum - tol at any week count, with its earliest week
  per crop         earliest week at which each crop's F1 (all 6 bands) reaches >= its best - tol_f1
The chosen pairs are then reported with their TEST scores (once stage 11 has evaluated INC), next to the
test score of the optimum - the honest estimate of what is lost by stopping early.

Week counts are converted to calendar dates (season start + 7 t days; the seasons start on 14 Oct (cool),
14 Feb (hot), 14 May (wet) in both crop years). Inputs: outputs/incremental_analysis/<analysis>/results/
(runs@*.csv validation, test_metrics.csv test). Outputs in .../results/earliness/ and .../figures/earliness/.
Cross-season section (report end, earliness_cross_season_<metric>.csv/.png): earliest usable week of every
season on a common %-of-season scale, test cost of stopping there, per-crop timing per season.
Note: the INC models were trained on a stratified 25 % subset for <= 10 epochs (pilot: ~1 pp lower OA than
full training, same ranking) - conclusions about WHEN and HOW MANY BANDS transfer, absolute OA is slightly low.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.config import ensure_dir, load_config, resolve
from src.evaluation.loader import _parse_list
from src.training.experiments import inc_weeks
from src.training.layout import paths

MODELS = [("cnn1d", "1D CNN"), ("cnn1d_lstm", "1D CNN-LSTM"), ("cnn2d", "2D CNN"), ("cnn3d", "3D CNN"),
          ("cnn3d_doy", "3D CNN + DoY"), ("random_forest", "Random Forest")]
COLORS = {"cnn1d": "#E69F00", "cnn1d_lstm": "#56B4E9", "cnn2d": "#009E73", "cnn3d": "#0072B2",
          "cnn3d_doy": "#CC79A7", "random_forest": "#D55E00"}
BANDS = ["NDVI", "EVI", "SAVI", "NDWI", "VV", "VH"]
CROPS = ["Cassava", "Corn", "Paddy", "Sugarcane"]
SEASONS = ["cool", "hot", "wet"]
START = {"cool": "10-14", "hot": "02-14", "wet": "05-14"}           # month-day of the season start (both years)
END = {"cool": "02-14", "hot": "05-14", "wet": "10-14"}             # month-day of the season end


def week_date(season: str, weeks: int) -> str:
    """'up to ~DD Mon' for the end of week t (season start + 7 t - 1 days), year-independent."""
    s0 = pd.Timestamp(f"2001-{START[season]}")
    e = pd.Timestamp(f"{2002 if season == 'cool' else 2001}-{END[season]}")
    return min(s0 + pd.Timedelta(days=7 * int(weeks) - 1), e).strftime("%d %b")


def band_label(n: int) -> str:
    return "+".join(BANDS[:n]) if n <= 2 else f"{BANDS[0]}..{BANDS[n - 1]} ({n})"


def load(metric: str):
    lay = paths("INC")
    rdir = resolve(lay["results"])
    runs = pd.concat([pd.read_csv(f) for f in sorted(rdir.glob("runs*.csv"))]).drop_duplicates("run_id", keep="last")
    runs = runs[runs.experiment == "INC"].copy()
    runs["n_bands"] = runs.bands.map(lambda b: len(_parse_list(b)))
    runs = runs.rename(columns={"T_use": "weeks"})
    runs["val"] = runs[f"val_{metric}"] * (100 if metric == "overall_accuracy" else 1)
    for c in CROPS:
        runs[f"val_f1_{c}"] = runs.get(f"val_f1_{c}")
    tp = rdir / "test_metrics.csv"
    test = pd.read_csv(tp) if tp.exists() else pd.DataFrame(columns=["run_id"])
    if len(test):
        t = test[["run_id", metric] + [f"f1_{c}" for c in CROPS if f"f1_{c}" in test]].rename(
            columns={metric: "test", **{f"f1_{c}": f"test_f1_{c}" for c in CROPS}})
        if metric == "overall_accuracy":
            t["test"] = 100 * t["test"]
        runs = runs.merge(t, on="run_id", how="left")
    else:
        runs["test"] = np.nan
    return runs, lay, len(test)


def analyse(g: pd.DataFrame, tol: float) -> dict:
    """g: runs of one season x model. Selection on validation; test reported alongside."""
    best = g.loc[g.val.idxmax()]
    ok = g[g.val >= best.val - tol]
    # earliest week: smallest week count that has any band set within tol; fewest bands at that week
    w_min = int(ok.weeks.min())
    e = ok[ok.weeks == w_min].sort_values(["n_bands", "val"], ascending=[True, False]).iloc[0]
    # fewest bands: smallest band count within tol at any week; earliest week for it
    b_min = int(ok.n_bands.min())
    f = ok[ok.n_bands == b_min].sort_values(["weeks", "val"], ascending=[True, False]).iloc[0]
    return {"best_bands": int(best.n_bands), "best_weeks": int(best.weeks), "best_val": best.val, "best_test": best.test,
            "early_weeks": w_min, "early_bands": int(e.n_bands), "early_val": e.val, "early_test": e.test,
            "fewest_bands": b_min, "fewest_bands_weeks": int(f.weeks), "fewest_val": f.val, "fewest_test": f.test,
            "pairs": len(g)}


def week_curve(g: pd.DataFrame) -> pd.DataFrame:
    """Per week count: the band set with the best VALIDATION score, with its test score (selection on validation)."""
    return g.loc[g.groupby("weeks").val.idxmax()].set_index("weeks").sort_index()[["n_bands", "val", "test"]]


def cross_season(runs, res, crops, T_full, args, mname, unit, has_test, rdir, fdir) -> list[str]:
    """Seasons side by side: earliest usable week of each season (any model, and per model) on a common
    %-of-season / calendar scale, what stopping there costs on TEST, and per-crop timing per season."""
    tol0 = args.tol[0]
    # season level: the season's best pair over all models; earliest week at which ANY model is within tol of it
    srows = []
    for s in SEASONS:
        g = runs[runs.season == s]
        if g.empty:
            continue
        best = g.loc[g.val.idxmax()]
        for tol in args.tol:
            ok = g[g.val >= best.val - tol]
            w = int(ok.weeks.min())
            e = ok[ok.weeks == w].sort_values(["val"], ascending=False).iloc[0]
            srows.append({"season": s, "tolerance": tol, "season_weeks": T_full[s],
                          "best_model": best.model, "best_bands": int(best.n_bands), "best_weeks": int(best.weeks),
                          "best_val": best.val, "best_test": best.test,
                          "early_weeks": w, "early_date": week_date(s, w), "early_share_of_season": w / T_full[s],
                          "weeks_saved": T_full[s] - w, "early_model": e.model, "early_bands": int(e.n_bands),
                          "early_val": e.val, "early_test": e.test, "test_cost": best.test - e.test})
    srow = pd.DataFrame(srows)
    srow.round(4).to_csv(rdir / f"earliness_cross_season_{args.metric}.csv", index=False)
    name = dict(MODELS)

    # ---- figure 4: cross-season comparison ---------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    ax = axes[0]
    scol = {"cool": "#0072B2", "hot": "#D55E00", "wet": "#009E73"}
    for s in SEASONS:
        r = srow[(srow.season == s) & (srow.tolerance == tol0)]
        if r.empty:
            continue
        m = r.iloc[0].best_model
        c = week_curve(runs[(runs.season == s) & (runs.model == m)])
        x = 100 * c.index / T_full[s]
        ax.plot(x, c.val - c.val.max(), "-o", ms=3, color=scol[s], label=f"{s} - {name[m]} (validation)")
        if has_test and c.test.notna().any():
            ref = c.test[c.val.idxmax()]
            ax.plot(x, c.test - ref, "--", lw=1, color=scol[s], label=f"{s} - same pairs on test")
        w = r.iloc[0].early_weeks
        ax.axvline(100 * w / T_full[s], color=scol[s], lw=0.8, alpha=0.6)
    ax.axhline(-tol0, color="k", lw=0.8, ls=":")
    ax.set_ylim(bottom=max(ax.get_ylim()[0], -15 if unit else -0.15))
    ax.set_xlabel("share of the season used (%)")
    ax.set_ylabel(f"{mname} minus the optimum")
    ax.set_title(f"Season-best model: loss vs % of season (dotted: -{tol0:g} {unit})", fontsize=9, fontweight="bold")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)

    ax = axes[1]                                           # per model x season: earliest share of season within tol0
    r0 = res[res.tolerance == tol0].set_index(["model", "season"])
    mat = np.full((len(MODELS), len(SEASONS)), np.nan)
    for i, (m, _) in enumerate(MODELS):
        for j, s in enumerate(SEASONS):
            if (m, s) in r0.index:
                mat[i, j] = 100 * r0.loc[(m, s), "early_share_of_season"]
    ax.imshow(mat, cmap="viridis_r", vmin=40, vmax=100, aspect="auto")
    for i, (m, _) in enumerate(MODELS):
        for j, s in enumerate(SEASONS):
            if (m, s) in r0.index:
                q = r0.loc[(m, s)]
                ax.text(j, i, f"wk {int(q.early_weeks)} ({q.early_date})\n{mat[i, j]:.0f} %, {int(q.early_bands)} bands",
                        ha="center", va="center", fontsize=7, color="white" if mat[i, j] > 75 else "black")
    ax.set_xticks(range(len(SEASONS)), [f"{s}\n({T_full[s]} wk)" for s in SEASONS])
    ax.set_yticks(range(len(MODELS)), [n for _, n in MODELS], fontsize=8)
    ax.set_title(f"Earliest week within {tol0:g} {unit} of each model's optimum", fontsize=9, fontweight="bold")

    ax = axes[2]                                           # per crop x season, season-best model
    if len(crops):
        for j, s in enumerate(SEASONS):
            r = srow[(srow.season == s) & (srow.tolerance == tol0)]
            if r.empty:
                continue
            d = crops[(crops.season == s) & (crops.model == r.iloc[0].best_model)].set_index("crop").reindex(CROPS)
            ax.bar(np.arange(len(CROPS)) + (j - 1) * 0.27, 100 * d.earliest_weeks / T_full[s], 0.27,
                   color=scol[s], label=f"{s} ({name[r.iloc[0].best_model]})")
        ax.set_xticks(range(len(CROPS)), CROPS)
        ax.set_ylim(0, 105)
        ax.set_ylabel("earliest share of the season (%)")
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=0.3)
        ax.set_title(f"Per crop: F1 within {args.tol_f1:g} of its best (all 6 bands)", fontsize=9, fontweight="bold")
    fig.suptitle(f"Earliness across seasons ({mname}; selection on validation"
                 f"{', test of the selected pairs dashed' if has_test else ''})", fontsize=10)
    fig.tight_layout()
    fig.savefig(fdir / f"earliness_cross_season_{args.metric}.png", dpi=200)
    plt.close(fig)

    # ---- report section ------------------------------------------------------------------------------------------
    f = (lambda v: f"{v:.1f}") if unit else (lambda v: f"{v:.3f}")
    L = ["", "## Across seasons", "",
         "Season level: the season's best (model, bands, weeks) pair over all models, and the earliest week at which "
         "ANY model reaches within the tolerance of it (validation). Test cost = test score of the optimum minus "
         "test score of the early pair.", "",
         "| season | tol | optimum: model, bands, weeks - val / test | earliest usable: week (date, % of season, weeks saved) "
         "| model, bands - val / test | test cost |", "|---|---|---|---|---|---|"]
    for r in srow.itertuples():
        L.append(f"| {r.season} | {r.tolerance:g} | {name[r.best_model]}, {r.best_bands}, {r.best_weeks} - "
                 f"{f(r.best_val)} / {f(r.best_test)} | {r.early_weeks} (to {r.early_date}, "
                 f"{100 * r.early_share_of_season:.0f} %, {r.weeks_saved}) | {name[r.early_model]}, {r.early_bands} - "
                 f"{f(r.early_val)} / {f(r.early_test)} | {f(r.test_cost)} |")
    r0 = res[res.tolerance == tol0]
    L += ["", f"Per model, tolerance {tol0:g} {unit}: earliest week (date, % of season), bands; test cost of stopping there", "",
          "| model | " + " | ".join(SEASONS) + " | mean % of season |", "|---|" + "---|" * (len(SEASONS) + 1)]
    for m, n in MODELS:
        d = r0[r0.model == m].set_index("season")
        cells = [f"{int(d.loc[s, 'early_weeks'])} ({d.loc[s, 'early_date']}, {100 * d.loc[s, 'early_share_of_season']:.0f} %), "
                 f"{int(d.loc[s, 'early_bands'])} b; {f(d.loc[s, 'best_test'] - d.loc[s, 'early_test'])}"
                 if s in d.index else "-" for s in SEASONS]
        L.append(f"| {n} | " + " | ".join(cells) + f" | {100 * d.early_share_of_season.mean():.0f} % |")
    if len(crops):
        L += ["", f"Per crop (season-best model, all 6 bands): earliest week within {args.tol_f1:g} F1 of the crop's "
                  "best (date, % of season) - validation F1 / test F1 at that week", "",
              "| crop | " + " | ".join(SEASONS) + " |", "|---|" + "---|" * len(SEASONS)]
        for c in CROPS:
            cells = []
            for s in SEASONS:
                r = srow[(srow.season == s) & (srow.tolerance == tol0)]
                d = crops[(crops.season == s) & (crops.crop == c)]
                d = d[d.model == r.iloc[0].best_model] if len(r) else d.iloc[:0]
                if d.empty:
                    cells.append("-")
                    continue
                q = d.iloc[0]
                cells.append(f"{int(q.earliest_weeks)} ({q.earliest_date}, {100 * q.earliest_weeks / T_full[s]:.0f} %) - "
                             f"{q.val_f1_at_earliest:.2f} / {q.test_f1_at_earliest:.2f}")
            L.append(f"| {c} | " + " | ".join(cells) + " |")
    L += ["", "Caveat: INC models use a 25 % training subset and <= 10 epochs (~1 pp lower OA than full training, "
              "same ranking); week counts are on a stride of 2 (1, 2, 4, ...), so 'earliest' is accurate to 2 weeks."]
    return L


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metric", default="overall_accuracy", choices=["overall_accuracy", "macro_f1"])
    ap.add_argument("--tol", nargs="+", type=float, default=[1.0, 2.0],
                    help="tolerance below the optimum (OA: percentage points; macro-F1: absolute)")
    ap.add_argument("--tol-f1", type=float, default=0.02, help="per-crop F1 tolerance")
    args = ap.parse_args()
    if args.metric == "macro_f1" and max(args.tol) >= 1:
        args.tol = [t / 100 for t in args.tol]
    cfg = load_config()
    T_full = cfg["preprocessing"]["temporal"]["timesteps"]
    runs, lay, n_test = load(args.metric)
    has_test = runs.test.notna().any()
    unit = "pp" if args.metric == "overall_accuracy" else ""
    mname = {"overall_accuracy": "OA (%)", "macro_f1": "macro-F1"}[args.metric]
    rdir, fdir = ensure_dir(Path(lay["results"]) / "earliness"), ensure_dir(Path(lay["figures"]) / "earliness")

    rows, crop_rows = [], []
    for s in SEASONS:
        for m, name in MODELS:
            g = runs[(runs.season == s) & (runs.model == m)]
            if g.empty:
                continue
            want = inc_weeks(T_full[s], cfg["experiments"]["training"].get("incremental_week_stride", 1))
            complete = len(g) == 6 * len(want) and set(g.weeks) == set(want)
            for tol in args.tol:
                r = analyse(g, tol)
                rows.append({"season": s, "model": m, "architecture": name, "tolerance": tol, "complete_grid": complete,
                             **r, "early_date": week_date(s, r["early_weeks"]),
                             "early_share_of_season": r["early_weeks"] / T_full[s],
                             "best_date": week_date(s, r["best_weeks"])})
            full = g[g.n_bands == 6].sort_values("weeks")
            for c in CROPS:
                col = f"val_f1_{c}"
                if col not in full or full[col].isna().all():
                    continue
                bestc = full[col].max()
                hit = full[full[col] >= bestc - args.tol_f1]
                w = int(hit.weeks.min())
                tcol = f"test_f1_{c}"
                crop_rows.append({"season": s, "model": m, "crop": c, "best_val_f1": bestc,
                                  "earliest_weeks": w, "earliest_date": week_date(s, w),
                                  "val_f1_at_earliest": float(hit[hit.weeks == w][col].iloc[0]),
                                  "test_f1_at_earliest": float(hit[hit.weeks == w][tcol].iloc[0]) if tcol in hit else np.nan})
    res, crops = pd.DataFrame(rows), pd.DataFrame(crop_rows)
    res.round(4).to_csv(rdir / f"earliness_{args.metric}.csv", index=False)
    crops.round(4).to_csv(rdir / "earliness_per_crop_f1.csv", index=False)

    # ---- figure 1: best score over band sets vs weeks (the earliness curve), one panel per season --------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    tol0 = args.tol[0]
    for ax, s in zip(axes, SEASONS):
        for m, name in MODELS:
            g = runs[(runs.season == s) & (runs.model == m)]
            if g.empty:
                continue
            env = g.groupby("weeks").val.max()
            all6 = g[g.n_bands == 6].set_index("weeks").val.sort_index()
            ax.plot(env.index, env.values, "-o", ms=3, color=COLORS[m], label=name)
            ax.plot(all6.index, all6.values, ":", lw=1, color=COLORS[m])
            r = res[(res.season == s) & (res.model == m) & (res.tolerance == tol0)]
            if len(r):
                r = r.iloc[0]
                ax.plot(r.early_weeks, r.early_val, marker="v", ms=9, color=COLORS[m], mec="k", mew=0.6)
        ax.set_title(f"{s} season (starts {pd.Timestamp('2001-' + START[s]).strftime('%d %b')})", fontweight="bold")
        ax.set_xlabel("weeks of data used")
        ticks = sorted(runs[runs.season == s].weeks.unique())
        ax.set_xticks(ticks, [f"{t}\n{week_date(s, t)}" for t in ticks], fontsize=7)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"validation {mname}")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle(f"How early? Best {mname} over band sets vs weeks (solid; dotted = all 6 bands). "
                 f"Triangle: earliest week within {tol0:g} {unit} of the model's optimum", fontsize=10)
    fig.tight_layout()
    fig.savefig(fdir / f"earliness_curves_{args.metric}.png", dpi=200)
    plt.close(fig)

    # ---- figure 2: fewest bands needed at each week (within tol of the optimum) --------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, s in zip(axes, SEASONS):
        for m, name in MODELS:
            g = runs[(runs.season == s) & (runs.model == m)]
            if g.empty:
                continue
            best = g.val.max()
            need = g[g.val >= best - tol0].groupby("weeks").n_bands.min()
            ax.step(need.index, need.values, where="post", color=COLORS[m], label=name, lw=1.5)
            ax.plot(need.index, need.values, "o", ms=3, color=COLORS[m])
        ax.set_yticks(range(1, 7), [f"{i} ({BANDS[i - 1]})" for i in range(1, 7)], fontsize=8)
        ax.set_ylim(0.5, 6.5)
        ax.set_title(f"{s} season", fontweight="bold")
        ax.set_xlabel("weeks of data used")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("fewest bands within tolerance")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"How many bands? Fewest cumulative bands reaching the model's optimum - {tol0:g} {unit} "
                 f"(validation); weeks without a point never reach it", fontsize=10)
    fig.tight_layout()
    fig.savefig(fdir / f"fewest_bands_{args.metric}.png", dpi=200)
    plt.close(fig)

    # ---- figure 3: per-crop earliest week (all bands) ------------------------------------------------------------
    if len(crops):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
        for ax, s in zip(axes, SEASONS):
            d = crops[crops.season == s]
            for k, (m, name) in enumerate(MODELS):
                dm = d[d.model == m].set_index("crop").reindex(CROPS)
                ax.bar(np.arange(len(CROPS)) + (k - 2.5) * 0.13, dm.earliest_weeks, 0.13, color=COLORS[m], label=name)
            ax.set_xticks(range(len(CROPS)), CROPS)
            ax.set_title(f"{s} season (full season = {T_full[s]} weeks)", fontweight="bold")
            ax.grid(axis="y", alpha=0.3)
        axes[0].set_ylabel("earliest week (all 6 bands)")
        axes[0].legend(fontsize=7, ncol=2)
        fig.suptitle(f"Per crop: earliest week whose F1 is within {args.tol_f1:g} of that crop's best F1 (validation)",
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(fdir / "earliness_per_crop.png", dpi=200)
        plt.close(fig)

    # ---- report -----------------------------------------------------------------------------------------------
    L = [f"# How early, and how many bands? (incremental analysis, {mname})", "",
         f"Selection on validation; {'test scores of the selected pairs reported' if has_test else 'TEST NOT EVALUATED YET - validation only'}.",
         f"Runs: {len(runs)}; test-evaluated: {n_test}. Models trained on a 25 % stratified subset, <= 10 epochs.", ""]
    for tol in args.tol:
        L += [f"## Tolerance {tol:g} {unit} below each model's optimum", "",
              "| season | model | optimum (bands, weeks) | earliest: weeks (date, % of season), bands | fewest bands (at weeks) |"
              + (" test: optimum / earliest / fewest |" if has_test else ""),
              "|---|---|---|---|---|" + ("---|" if has_test else "")]
        for r in res[res.tolerance == tol].itertuples():
            line = (f"| {r.season} | {r.architecture}{'' if r.complete_grid else ' (partial)'} | {r.best_val:.1f} "
                    f"({r.best_bands}, {r.best_weeks}) | {r.early_weeks} (to {r.early_date}, {100 * r.early_share_of_season:.0f} %), "
                    f"{r.early_bands} - {r.early_val:.1f} | {r.fewest_bands} (at {r.fewest_bands_weeks}) - {r.fewest_val:.1f} |")
            if has_test:
                line += f" {r.best_test:.1f} / {r.early_test:.1f} / {r.fewest_test:.1f} |"
            L.append(line)
        L.append("")
    if len(crops):
        L += [f"## Per crop (all 6 bands): earliest week within {args.tol_f1:g} F1 of the crop's best", "",
              "| season | crop | " + " | ".join(n for _, n in MODELS) + " |", "|---|---|" + "---|" * len(MODELS)]
        for s in SEASONS:
            for c in CROPS:
                d = crops[(crops.season == s) & (crops.crop == c)].set_index("model")
                if d.empty:
                    continue
                L.append(f"| {s} | {c} | " + " | ".join(
                    f"{int(d.loc[m, 'earliest_weeks'])} ({d.loc[m, 'earliest_date']})" if m in d.index else "-"
                    for m, _ in MODELS) + " |")
    L += cross_season(runs, res, crops, T_full, args, mname, unit, has_test, rdir, fdir)
    (rdir / f"earliness_report_{args.metric}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nfigures: {fdir}\ntables:  {rdir}")


if __name__ == "__main__":
    main()
