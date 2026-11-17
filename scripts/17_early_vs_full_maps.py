#!/usr/bin/env python
"""Stage 17 - early-season vs full-season site maps (incremental-analysis models, no retraining).

    python scripts/17_early_vs_full_maps.py
    python scripts/17_early_vs_full_maps.py --instances hot_2022 --sites site_Chainat
    python scripts/17_early_vs_full_maps.py --simple --instances wet_2022 --sites site_Suphanburi

Per season x model two incremental-analysis (INC) models are mapped on the 4 sites (instances: configs
early_season.instances): the full season with all 6 bands, and the early pair of configs/experiments.yaml
early_season (since 2026-10-27: the earliest week whose validation OA reaches early_season.accuracy_threshold_pct,
75 %, with the fewest bands at that week; models that never reach it use their optimum). Both are trained the same
way (25 % training subset, <= 10 epochs). Maps:
scripts/12_predict_regions.py --experiment INC --early-season -> <key>_inc_T<weeks>.tif

Outputs
  outputs/figures/maps/early_vs_full/<instance>_<site>.png   rows = models; columns = full-season map, early-season
      map, change (grey = same class, black = class changed); reference labels top left. Crop-constrained maps.
  outputs/figures/maps/early_vs_full/simple/<instance>_<site>.png   --simple: rows = models; columns = full-season map,
      early-season map only (no reference, no change panel, no summary / table / report)
  outputs/figures/maps/early_vs_full/summary.png              held-out OA full vs early, map agreement, per model x instance
  outputs/results/early_vs_full/comparison.csv                one row per instance x site x model
  outputs/results/early_vs_full/report.md
Scores: held-out (val + test) pixels, reference Unknown Crops excluded (metrics_heldout_known_constrained).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from src.common.config import ensure_dir, load_config, resolve
from src.labels.harmonize_classes import class_tables


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), Path(__file__).parent / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


panels = _script("13_map_panels.py")
early = _script("16_earliness_analysis.py")
MODELS = panels.MODELS                    # (A key, label); INC map key = <A key>[_vreg]_inc_T<weeks>


def inc_key(key: str, T: int) -> str:
    """INC map key: the incremental analysis keeps the "reg" 3D CNNs (_vreg), Experiment A the base ones."""
    return f"{key}{'_vreg' if key.startswith('cnn3d') and not key.endswith('_vreg') else ''}_inc_T{T:02d}"
THR = float((load_config()["experiments"].get("early_season") or {}).get("accuracy_threshold_pct", 75))
CHANGE = ListedColormap(["white", "#d9d9d9", "#000000"])     # 0 no data, 1 same class, 2 changed (black: red is Built Area)


def metrics(d: Path, key: str) -> dict:
    try:
        r = json.loads((d / f"{key}.json").read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    m = r.get("metrics_heldout_known_constrained") or {}
    return {"T": r.get("T_use"), "oa": m.get("overall_accuracy"), "f1": m.get("macro_f1"),
            "area": r.get("area_share_constrained", {})}


def simple_figures(insts, sites, root, cmap, classes, T_full, T_early) -> None:
    """Rows = models; columns = full-season map | early-season map (no scores on the maps)."""
    fdir = ensure_dir("outputs/figures/maps/early_vs_full/simple")
    legend = [Patch(fc=c["color"], ec="black", lw=0.3, label=c["name"]) for c in classes]
    for iid in insts:
        season = iid.split("_")[0]
        for site in sites:
            d = root / iid / site
            fig, axes = plt.subplots(len(MODELS), 2, figsize=(4.6, 2.0 * len(MODELS) + 1.0), squeeze=False)
            for i, (key, name) in enumerate(MODELS):
                Te = T_early[season][key.replace("_vreg", "")]
                kf, ke = inc_key(key, T_full[season]), inc_key(key, Te)
                panels.draw(axes[i, 0], panels.load_codes(d / f"{kf}.tif", 2), cmap)
                panels.draw(axes[i, 1], panels.load_codes(d / f"{ke}.tif", 2), cmap)
                axes[i, 0].text(-0.06, 0.5, name, transform=axes[i, 0].transAxes, rotation=90, ha="right",
                                va="center", fontsize=8, fontweight="bold")
                axes[i, 1].set_title(f"Early: {Te} wk (to {early.week_date(season, Te)})", fontsize=7,
                                     fontweight="bold" if i == 0 else "normal")
            axes[0, 0].set_title(f"Full season ({T_full[season]} wk)", fontsize=8, fontweight="bold")
            fig.suptitle(f"{iid.replace('_', ' ')} - {panels.site_label(site)}: full vs early season",
                         fontsize=10, y=0.997)
            fig.legend(handles=legend, loc="lower center", ncol=4, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
            fig.subplots_adjust(left=0.07, right=0.99, top=1 - 0.5 / fig.get_figheight(),
                                bottom=0.75 / fig.get_figheight(), wspace=0.04, hspace=0.14)
            fig.savefig(fdir / f"{iid}_{site}.png", dpi=200)
            plt.close(fig)
            print(fdir / f"{iid}_{site}.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", nargs="+")
    ap.add_argument("--sites", nargs="+")
    ap.add_argument("--simple", action="store_true", help="full | early columns only; figures only")
    args = ap.parse_args()
    cfg = load_config()
    keep = set(class_tables(cfg["labels"]).name)              # honours include_unknown_crops (7-class schema)
    classes = [c for c in sorted(cfg["labels"]["classes"], key=lambda c: c["index"]) if c["name"] in keep]
    colors = np.ones((256, 4))
    for c in classes:
        colors[c["code"]] = matplotlib.colors.to_rgba(c["color"])
    cmap = ListedColormap(colors)
    legend = [Patch(fc=c["color"], ec="black", lw=0.3, label=c["name"]) for c in classes] + [
        Patch(fc="#d9d9d9", ec="black", lw=0.3, label="same class"), Patch(fc="#000000", ec="black", lw=0.3, label="class changed")]
    T_full = cfg["preprocessing"]["temporal"]["timesteps"]
    T_early = cfg["experiments"]["early_season"]["weeks"]
    insts = (args.instances or cfg["experiments"]["early_season"].get("instances")
             or cfg["experiments"]["study"]["season_instances"])
    sites = args.sites or [s["name"] for s in cfg["experiments"]["inference"]["sites"]]
    root = resolve(panels.PRED)
    fdir, rdir = ensure_dir("outputs/figures/maps/early_vs_full"), ensure_dir("outputs/results/early_vs_full")
    crops = ["Cassava", "Corn", "Paddy", "Sugarcane"]

    if args.simple:
        simple_figures(insts, sites, root, cmap, classes, T_full, T_early)
        return

    rows = []
    for iid in insts:
        season = iid.split("_")[0]
        for site in sites:
            d = root / iid / site
            fig, axes = plt.subplots(len(MODELS), 4, figsize=(8.2, 2.0 * len(MODELS) + 0.9), squeeze=False,
                                     gridspec_kw={"width_ratios": [1, 1, 1, 1]})
            ref = panels.load_codes(d / "reference.tif", 1)
            for i, (key, name) in enumerate(MODELS):
                kf = inc_key(key, T_full[season])
                ke = inc_key(key, T_early[season][key.replace("_vreg", "")])
                full = panels.load_codes(d / f"{kf}.tif", 2)
                ear = panels.load_codes(d / f"{ke}.tif", 2)
                mf, me = metrics(d, kf), metrics(d, ke)
                agree = np.nan
                change = None
                if full is not None and ear is not None:
                    valid = (full > 0) & (ear > 0)
                    change = np.where(valid, np.where(full == ear, 1, 2), 0)
                    agree = float((full[valid] == ear[valid]).mean()) if valid.any() else np.nan
                Te = me.get("T")
                rows.append({"instance": iid, "season": season, "site": site, "model": key, "architecture": name,
                             "weeks_full": mf.get("T") or T_full[season], "weeks_early": Te,
                             "early_date": early.week_date(season, Te) if Te else None,
                             "oa_full": mf.get("oa"), "oa_early": me.get("oa"),
                             "f1_full": mf.get("f1"), "f1_early": me.get("f1"), "map_agreement": agree,
                             **{f"area_{c}_full": mf.get("area", {}).get(c) for c in crops},
                             **{f"area_{c}_early": me.get("area", {}).get(c) for c in crops}})
                ax0 = axes[i, 0]
                if i == 0:
                    panels.draw(ax0, ref, cmap, missing="no reference")
                    if ref is not None:
                        panels.scalebar(ax0)
                    ax0.set_title("Reference labels", fontsize=8, fontweight="bold")
                else:
                    ax0.axis("off")
                ax0.text(-0.08, 0.5, name, transform=ax0.transAxes, rotation=90, ha="right", va="center",
                         fontsize=8, fontweight="bold")
                panels.draw(axes[i, 1], full, cmap)                    # no scores on the maps (user request)
                panels.draw(axes[i, 2], ear, cmap, missing="early map not predicted yet")
                panels.draw(axes[i, 3], None if change is None else change, CHANGE, None, missing="-")
                if change is not None:
                    axes[i, 3].images[0].set_clim(0, 2)
                    axes[i, 3].text(0.02, 0.98, f"same class {agree:.0%}", ha="left", va="top", fontsize=6,
                                    transform=axes[i, 3].transAxes,
                                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
                if i == 0:
                    axes[0, 1].set_title(f"Full season ({T_full[season]} wk)", fontsize=8, fontweight="bold")
                    axes[0, 3].set_title("Change full -> early", fontsize=8, fontweight="bold")
                axes[i, 2].set_title(f"Early: {Te} wk (to {early.week_date(season, Te)})" if Te else "Early season",
                                     fontsize=7, fontweight="bold" if i == 0 else "normal")
            fig.suptitle(f"{iid.replace('_', ' ')} - {panels.site_label(site)}: full-season vs early-season maps "
                         "(7-class, incremental-analysis models)", fontsize=10, y=0.997)
            fig.legend(handles=legend, loc="lower center", ncol=5, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
            fig.text(0.5, 0.045, "Incremental-analysis models (25 % training subset, <= 10 epochs). Full: all 6 bands, full season.\n"
                     f"Early: the earliest week (and its fewest bands) reaching {THR:g} % validation OA "
                     "(models that never reach it: their optimum).",
                     ha="center", va="center", fontsize=6, color="#444", linespacing=1.4)
            fig.subplots_adjust(left=0.05, right=0.995, top=1 - 0.5 / fig.get_figheight(),
                                bottom=1.0 / fig.get_figheight(), wspace=0.04, hspace=0.12)
            fig.savefig(fdir / f"{iid}_{site}.png", dpi=200)
            plt.close(fig)
            print(f"{iid}_{site}.png")

    df = pd.DataFrame(rows)
    df["d_oa"] = df.oa_early - df.oa_full
    df["d_f1"] = df.f1_early - df.f1_full
    df.round(4).to_csv(rdir / "comparison.csv", index=False)
    ok = df.dropna(subset=["oa_full", "oa_early"])
    if ok.empty:
        print("no early-season maps yet")
        return

    # ---- summary figure: per model x instance, mean over the 4 sites ----------------------------------------------
    g = ok.groupby(["architecture", "instance"], sort=False)[["oa_full", "oa_early", "d_oa", "map_agreement"]].mean()
    order = [n for _, n in MODELS]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    for ax, col, title, cm, vr in ((axes[0], "d_oa", "Held-out OA: early minus full (pp, mean of 4 sites)", "RdBu", 5),
                                   (axes[1], "map_agreement", "Map agreement full vs early (% of pixels, mean of 4 sites)",
                                    "viridis", None)):
        mat = g[col].unstack().reindex(index=order, columns=insts) * 100
        im = ax.imshow(mat.values, cmap=cm, aspect="auto", vmin=-vr if vr else 50, vmax=vr if vr else 100)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat.values[i, j]
                if v == v:
                    ax.text(j, i, f"{v:+.1f}" if vr else f"{v:.0f}", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(len(insts)), [i.replace("_", "\n") for i in insts], fontsize=8)
        ax.set_yticks(range(len(order)), order, fontsize=8)
        ax.set_title(title, fontsize=9, fontweight="bold")
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(fdir / "summary.png", dpi=200)
    plt.close(fig)

    # ---- report ---------------------------------------------------------------------------------------------------
    s = ok.groupby(["season", "architecture"], sort=False).agg(
        weeks_early=("weeks_early", "first"), weeks_full=("weeks_full", "first"), oa_full=("oa_full", "mean"),
        oa_early=("oa_early", "mean"), d_oa=("d_oa", "mean"), d_oa_min=("d_oa", "min"), d_oa_max=("d_oa", "max"),
        agreement=("map_agreement", "mean"), n=("site", "size")).reset_index()
    L = ["# Early-season vs full-season site maps (incremental-analysis models)", "",
         "Both maps of a pair come from incremental-analysis models (25 % training subset, <= 10 epochs); full = all 6 "
         f"bands over the full season, early = the earliest (bands, weeks) pair reaching {THR:g} % validation OA, "
         "so absolute OA is ~1 pp below the Experiment A maps; the early - full difference is the quantity of interest.", "",
         f"{len(ok)} map pairs ({ok.instance.nunique()} instances ({', '.join(sorted(ok.instance.unique()))}) x "
         f"{ok.site.nunique()} sites x models with both maps). Held-out (val + test) pixels of the 7-class reference. "
         f"Mean over sites{' and years' if ok.instance.str[-4:].nunique() > 1 else ''}.", "",
         "| season | model | weeks early / full (date) | OA full | OA early | change (pp, range) | map agreement |",
         "|---|---|---|---|---|---|---|"]
    for r in s.itertuples():
        L.append(f"| {r.season} | {r.architecture} | {int(r.weeks_early)} / {int(r.weeks_full)} "
                 f"(to {early.week_date(r.season, int(r.weeks_early))}) | {100 * r.oa_full:.1f} | {100 * r.oa_early:.1f} | "
                 f"{100 * r.d_oa:+.1f} ({100 * r.d_oa_min:+.1f} to {100 * r.d_oa_max:+.1f}) | {100 * r.agreement:.0f} % |")
    a = ok.groupby("season")[[f"area_{c}_full" for c in crops] + [f"area_{c}_early" for c in crops]].mean()
    L += ["", "Mapped crop area share (% of valid pixels, mean over models, sites and years):", "",
          "| season | " + " | ".join(f"{c} full / early" for c in crops) + " |", "|---|" + "---|" * len(crops)]
    for season, r in a.iterrows():
        L.append(f"| {season} | " + " | ".join(f"{100 * r[f'area_{c}_full']:.1f} / {100 * r[f'area_{c}_early']:.1f}"
                                              for c in crops) + " |")
    (rdir / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
