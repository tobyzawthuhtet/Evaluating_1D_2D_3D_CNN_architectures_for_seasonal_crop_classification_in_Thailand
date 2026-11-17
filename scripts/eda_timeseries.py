#!/usr/bin/env python
"""Seasonal time-series EDA per land-cover / crop class from the verified datacubes.

1. Sample training-partition pixels (label confidence >= 70) per class from
   verified cube blocks (src/visualization/timeseries_profiles.py).
2. Gap-filling check: apply the project gap filling + Butterworth smoothing
   (src/features/temporal.py, settings in configs/preprocessing.yaml) and
   report missing fractions before / after, and that observed values are kept.
3. Per class x week x band medians (raw: NaN weeks preserved, x = median actual
   observation date; processed: gap-filled + smoothed, x = week centre).
4. Figures per crop year (seasons of different years are never averaged):
   seasonal_profiles_<year>_raw.png / _gapfilled_smoothed.png (3 rows x 6 panels),
   gapfill_examples_<instance>.png, observation_availability.png.

Outputs: outputs/figures/eda_timeseries/, outputs/diagnostics/eda_timeseries/.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.common.config import ensure_dir, load_config
from src.common.logging_utils import get_logger
from src.visualization import timeseries_profiles as tp

FIG = "outputs/figures/eda_timeseries"
DIAG = "outputs/diagnostics/eda_timeseries"


def run_instance(iid: str, n_chunks: int, px: int, min_conf: int) -> dict:
    cfg = load_config()
    meta, vals, obs, attrs = tp.sample_instance(iid, n_chunks=n_chunks, px_per_chunk=px, min_confidence=min_conf)
    filled, rep = tp.gap_fill_check(vals, cfg["preprocessing"], causal=False)
    filled_c, rep_c = tp.gap_fill_check(vals, cfg["preprocessing"], causal=True)
    d = ensure_dir(DIAG)
    np.savez_compressed(d / f"samples_{iid}.npz", vals=vals, obs=obs, filled=filled, filled_causal=filled_c,
                        row=meta.row.to_numpy(), col=meta.col.to_numpy(), code=meta.code.to_numpy())
    raw = tp.median_profiles(meta, vals, obs, attrs)
    proc = tp.median_profiles_filled(meta, filled, attrs)
    per_class = []
    for cls, idx in meta.groupby("class").indices.items():
        _, r = tp.gap_fill_check(vals[idx], cfg["preprocessing"])
        per_class.append({"instance": iid, "class": cls, "n_px": len(idx), **r})
    reps = [{"instance": iid, "n_px": len(meta), **rep}, {"instance": iid, "n_px": len(meta), **rep_c}]
    return {"iid": iid, "meta": meta, "raw": raw, "proc": proc, "rep": reps, "filled_causal": filled_c,
            "per_class": per_class, "attrs": {k: attrs[k] for k in ("season_start", "season_end", "week_start")},
            "vals": vals, "filled": filled}


def plot_gapfill_examples(res: dict, out: Path, band: str = "NDVI", n: int = 3, seed: int = 0) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    b = tp.BANDS.index(band)
    meta, vals, filled = res["meta"], res["vals"], res["filled"]
    weeks = pd.to_datetime(res["attrs"]["week_start"]) + pd.Timedelta(days=3)
    classes = [c for c in tp.CLASS_COLORS if c in set(meta["class"])]
    fig, axes = plt.subplots(n, len(classes), figsize=(2.6 * len(classes), 2.0 * n), sharex=True, sharey=True,
                             squeeze=False)
    rng = np.random.default_rng(seed)
    from src.features.temporal import fill_linear

    for j, cls in enumerate(classes):
        idx = np.flatnonzero(meta["class"].to_numpy() == cls)
        # prefer pixels that actually have gaps, to show the filling
        gappy = idx[np.isnan(vals[idx, :, b]).sum(1) >= 2]
        pick = rng.choice(gappy if gappy.size >= n else idx, size=min(n, idx.size), replace=False)
        for i, p in enumerate(pick):
            ax = axes[i, j]
            x = vals[p, :, b]
            lin, _ = fill_linear(x[None])
            ax.plot(weeks, lin[0], color="0.6", lw=0.8, ls="--", label="linear gap fill")
            ax.plot(weeks, filled[p, :, b], color=tp.CLASS_COLORS[cls], lw=1.4, label="linear + zero-phase Butterworth")
            ax.plot(weeks, res["filled_causal"][p, :, b], color="k", lw=0.7, ls=":",
                    label="causal (forward fill + one-pass filter)")
            ax.plot(weeks, x, "o", color="k", ms=2.5, label="observed (weekly composite)")
            miss = np.isnan(x)
            ax.plot(weeks[miss], lin[0][miss], "x", color="crimson", ms=3, label="filled week")
            ax.grid(alpha=0.3, lw=0.4)
            if i == 0:
                ax.set_title(cls, fontsize=9, color=tp.CLASS_COLORS[cls])
            ax.tick_params(labelsize=6)
            for lbl in ax.get_xticklabels():
                lbl.set_rotation(40)
                lbl.set_ha("right")
    axes[0, 0].legend(fontsize=6, loc="lower left")
    fig.suptitle(f"Gap filling check – {res['iid']} {band}: random training pixels with >= 2 cloudy weeks", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_availability(raw: pd.DataFrame, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    insts = list(dict.fromkeys(raw.instance))
    classes = [c for c in tp.CLASS_COLORS if c in set(raw["class"])]
    fig, axes = plt.subplots(2, len(insts), figsize=(3.2 * len(insts), 5.6), squeeze=False)
    for j, iid in enumerate(insts):
        for i, band in enumerate(["NDVI", "VV"]):
            d = raw[(raw.instance == iid) & (raw.band == band)].pivot(index="class", columns="week", values="valid_frac")
            d = d.reindex(classes)
            im = axes[i, j].imshow(d.to_numpy() * 100, vmin=0, vmax=100, cmap="viridis", aspect="auto")
            axes[i, j].set_yticks(range(len(classes)), classes if j == 0 else [""] * len(classes), fontsize=7)
            axes[i, j].set_xticks(range(0, d.shape[1], 3), [str(w) for w in range(0, d.shape[1], 3)], fontsize=6)
            axes[i, j].set_title(f"{iid} – {'Sentinel-2' if band == 'NDVI' else 'Sentinel-1'}", fontsize=8)
            axes[i, j].set_xlabel("week of season", fontsize=7)
    fig.colorbar(im, ax=axes, shrink=0.6, label="% of sampled pixels with a valid observation")
    fig.suptitle("Observation availability per class and week (before gap filling)", fontsize=10)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", nargs="+")
    ap.add_argument("--n-chunks", type=int, default=200, help="random cube chunks per class")
    ap.add_argument("--px-per-chunk", type=int, default=25)
    ap.add_argument("--min-confidence", type=int, default=70)
    ap.add_argument("--iqr", action="store_true", help="shade the inter-quartile range")
    args = ap.parse_args()

    cfg = load_config()
    log = get_logger("eda_timeseries")
    insts = args.instances or cfg["experiments"]["study"]["season_instances"]
    fig_dir, diag = ensure_dir(FIG), ensure_dir(DIAG)
    with ProcessPoolExecutor(min(6, len(insts))) as ex:
        res = list(ex.map(run_instance, insts, [args.n_chunks] * len(insts), [args.px_per_chunk] * len(insts),
                          [args.min_confidence] * len(insts)))
    raw = pd.concat([r["raw"] for r in res])
    proc = pd.concat([r["proc"] for r in res])
    raw.to_csv(diag / "profiles_raw.csv", index=False)
    proc.to_csv(diag / "profiles_gapfilled_smoothed.csv", index=False)
    rep = pd.DataFrame([x for r in res for x in r["rep"]])
    pcl = pd.DataFrame([x for r in res for x in r["per_class"]])
    rep.to_csv(diag / "gapfill_check.csv", index=False)
    pcl.to_csv(diag / "gapfill_check_per_class.csv", index=False)
    counts = pd.concat([r["meta"].groupby("class").size().rename(r["iid"]) for r in res], axis=1).fillna(0).astype(int)
    counts.to_csv(diag / "sample_counts.csv")
    log.info("\n" + rep.to_string(index=False))
    log.info("samples per class:\n" + counts.to_string())

    ylims = tp.y_limits(raw.drop(columns=["q25", "q75"]) if not args.iqr else raw)
    sm = cfg["preprocessing"]["smoothing"]
    for year in sorted({int(i.split("_")[1]) for i in insts}):
        group = [f"{s}_{year}" for s in ("cool", "hot", "wet") if f"{s}_{year}" in insts]
        note = ("Median of training-partition pixels (label confidence >= 70) from verified cube blocks; "
                "Water, Trees, Built Area = Esri land cover; crops from OAE parcels (7-class schema).")
        tp.plot_seasonal_profiles(raw, group, fig_dir / f"seasonal_profiles_{year}_raw.png",
                                  f"Seasonal temporal profiles, crop year {year} – weekly composites, gaps kept as NaN",
                                  show_iqr=args.iqr, ylims=ylims,
                                  note=note + " Weeks with < 30 valid pixels (or < 5 %) of a class are left empty.")
        tp.plot_seasonal_profiles(proc, group, fig_dir / f"seasonal_profiles_{year}_gapfilled_smoothed.png",
                                  f"Seasonal temporal profiles, crop year {year} – gap-filled (linear) + zero-phase "
                                  f"Butterworth (order {sm['order']}, cutoff {sm['cutoff_cycles_per_step']} cycles/week)",
                                  show_iqr=args.iqr, ylims=ylims, note=note)
    for r in res:
        if r["iid"].startswith("wet") or r["iid"].startswith("cool"):
            plot_gapfill_examples(r, fig_dir / f"gapfill_examples_{r['iid']}.png")
    plot_availability(raw, fig_dir / "observation_availability.png")
    (diag / "run.json").write_text(json.dumps(vars(args), indent=2))
    log.info(f"figures -> {fig_dir}")


if __name__ == "__main__":
    main()
