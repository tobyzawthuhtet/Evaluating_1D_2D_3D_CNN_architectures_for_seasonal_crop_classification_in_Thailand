#!/usr/bin/env python
"""Publication figure + table: Experiment E, which phenological day-of-year (DoY) input helps the 3D CNN?

    python scripts/18d_expE_figure.py

Experiment E on the incremental-analysis settings (configs/experiments.yaml exp_e_train_fraction: 25 % stratified
training subset, "reg" 3D CNN, <= 10 epochs, seed 42, all 6 bands, full season): 3D CNN + DoY with green-up, peak or
senescence alone (outputs/results/test_metrics.csv, E_* runs); "none" and "all three" are the matching
incremental-analysis runs (outputs/incremental_analysis/subset_25pct/results/test_metrics.csv). One panel per season,
rows = test OA / test macro-F1, columns = seasons; every panel spans the same 3 pp so spreads compare.
Outputs: outputs/figures/performance/fig_expE_doy.{pdf,png}, outputs/results/expE_summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.common.config import ensure_dir, load_config, resolve

FONT, INK, INK2, MM = "Nimbus Sans", "#1a1a1a", "#52514e", 1 / 25.4
C_OA, C_F1 = "#2a78d6", "#eb6834"                  # validated categorical slots 1-2 (dataviz palette)
VARIANTS = [("none", "none (3D CNN)"), ("greenup", "green-up"), ("peak", "peak"), ("senescence", "senescence"),
            ("all", "all three")]
SPAN = 0.03                                         # x-axis span of every panel (3 pp)


def main() -> None:
    cfg = load_config()
    tr = cfg["experiments"]["training"]
    ts = cfg["preprocessing"]["temporal"]["timesteps"]
    pct = round(100 * tr["exp_e_train_fraction"])
    cw = "_cw" if tr.get("class_weighting") else ""
    test = pd.concat([pd.read_csv(resolve(p)) for p in
                      ("outputs/results/test_metrics.csv", f"outputs/incremental_analysis/subset_{pct}pct/results/test_metrics.csv")])
    test = test.drop_duplicates("run_id", keep="last").set_index("run_id")
    rows = []
    for s in ("cool", "hot", "wet"):
        for k, lab in VARIANTS:
            if k in ("none", "all"):
                m = "cnn3d" if k == "none" else "cnn3d_doy"
                rid = f"INC_{m}_{s}_T{ts[s]:02d}_NESNVVVH_b6{cw}_vreg_f{pct}_s42"
            else:
                rid = f"E_cnn3d_doy_{s}_T{ts[s]:02d}_NESNVVVH_doy_{k}{cw}_vreg_f{pct}_s42"
            r = test.loc[rid]
            rows.append({"season": s, "doy_input": k, "label": lab, "run_id": rid, "test_oa": r.overall_accuracy,
                         "test_macro_f1": r.macro_f1, "val_oa": r.get("val_overall_accuracy"),
                         "val_macro_f1": r.get("val_macro_f1")})
    df = pd.DataFrame(rows)
    df.round(4).to_csv(ensure_dir("outputs/results") / "expE_summary.csv", index=False)

    plt.rcParams.update({"font.family": FONT, "font.size": 7, "axes.linewidth": 0.5, "pdf.fonttype": 42,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#9a9a96"})
    # rows = metric, columns = season; every panel spans the same 3 pp around its own values
    fig, axs = plt.subplots(2, 3, figsize=(180 * MM, 100 * MM), sharey=True)
    fig.subplots_adjust(left=0.12, right=0.99, top=0.9, bottom=0.12, wspace=0.08, hspace=0.62)
    y = list(range(len(VARIANTS)))[::-1]
    for i, (col, name, color, mk) in enumerate((("test_oa", "Test OA", C_OA, "o"), ("test_macro_f1", "Test macro-F1", C_F1, "D"))):
        for ax, s in zip(axs[i], ("cool", "hot", "wet")):
            d = df[df.season == s].set_index("doy_input").loc[[k for k, _ in VARIANTS]]
            v = d[col]
            mid = (v.min() + v.max()) / 2
            ax.set_xlim(mid - SPAN / 2, mid + SPAN / 2)
            ax.axvline(v["none"], color="#9a9a96", lw=0.6, ls=(0, (3, 3)), zorder=0)
            ax.hlines(y, mid - SPAN / 2, v, color="#e3e2dd", lw=0.8, zorder=1)
            ax.scatter(v, y, s=30, marker=mk, color=color, edgecolor="white", linewidth=1.0, zorder=3)
            for xx, yy in zip(v, y):
                ax.text(xx + 0.0012, yy, f"{xx:.3f}", fontsize=5.6, color=INK2, va="center", ha="left")
            ax.set_yticks(y, [lab for _, lab in VARIANTS])
            ax.tick_params(length=2, width=0.4, labelsize=6.3)
            ax.grid(axis="x", color="#ecebe7", lw=0.5)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
            ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.01))
            ax.set_title(f"{s.capitalize()} (T = {ts[s]}) - {name}", fontsize=7.5, fontweight="bold", color=INK,
                         loc="left", pad=11)
            ax.text(0.0, 1.02, f"spread {100 * (v.max() - v.min()):.1f} pp", transform=ax.transAxes, fontsize=6,
                    color=INK2, va="bottom", ha="left")
    fig.text(0.99, 0.012, f"3D CNN + DoY, {pct} % training subset, <= {tr['incremental_max_epochs']} epochs, seed 42; "
             "dashed line: no DoY input. Every panel spans 3 pp.", ha="right", fontsize=5.8, color=INK2)
    out = ensure_dir("outputs/figures/performance") / "fig_expE_doy"
    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}.png", dpi=600)
    print(f"{out}.png / .pdf")
    print(df[["season", "doy_input", "test_oa", "test_macro_f1"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
