#!/usr/bin/env python
"""Pilot: does a stratified training subset preserve the incremental-analysis response surface?

    python scripts/09b_subsample_pilot.py                       # 25 %, 12 pairs (cool season)
    python scripts/09b_subsample_pilot.py --fraction 0.5

Re-trains band x week pairs that are already finished on the FULL training set, now on a stratified,
spatially spread subset (src/training/subsample.py; same validation set, same 10-epoch cap), and
compares validation OA / macro-F1 pair by pair (difference, rank correlation) plus the time per run.

Outputs: outputs/incremental_analysis/pilot_subsample/ (models/, results.csv, comparison.csv,
report.md). MLflow: scc_incremental_analysis (run ids end in _f<pct>).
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
from src.common.logging_utils import get_logger
from src.features.store import ProcessedStore
from src.training.experiments import NESTED, RunSpec
from src.training.full_runner import DeviceCache, run_full

OUT = "outputs/incremental_analysis/pilot_subsample"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fraction", type=float, default=0.25)
    ap.add_argument("--season", default="cool")
    ap.add_argument("--models", nargs="+", default=["cnn1d", "cnn2d", "cnn3d"])
    ap.add_argument("--weeks", nargs="+", type=int)
    ap.add_argument("--n-bands", nargs="+", type=int, default=[1, 6])
    args = ap.parse_args()

    cfg = load_config()
    log = get_logger("09b_subsample_pilot", per_host=True)
    tr = cfg["experiments"]["training"]
    T_full = cfg["preprocessing"]["temporal"]["timesteps"][args.season]
    weeks = args.weeks or [1, T_full]
    full = pd.concat([pd.read_csv(f) for f in resolve("outputs/incremental_analysis/results").glob("runs*.csv")])
    out = ensure_dir(OUT)
    store = ProcessedStore(args.season, cfg["preprocessing"]["smoothing"], log=log.info)
    cache = DeviceCache()
    rf_params = json.loads((resolve("models") / f"rf_tuning_{args.season}.json").read_text())["best"]
    rows = []
    res_p = out / "results.csv"
    done = set(pd.read_csv(res_p).run_id) if res_p.exists() else set()
    for T in weeks:
        for m in args.models:
            for nb in args.n_bands:
                ref = RunSpec("INC", m, args.season, T, tuple(NESTED[nb - 1]), 42,
                              ("greenup", "peak", "senescence") if m == "cnn3d_doy" else (), f"b{nb}",
                              model_variant="reg" if m.startswith("cnn3d") else "")
                spec = RunSpec(**{**ref.__dict__, "train_fraction": args.fraction})
                if ref.run_id not in set(full.run_id):
                    log.info(f"{ref.run_id}: no full-data result yet - skipped")
                    continue
                if spec.run_id in done:
                    continue
                log.info(f"=== pilot {spec.run_id}")
                row = run_full(spec, store, cfg, out / "models", cache,
                               rf_params=rf_params if m == "random_forest" else None, log=log.info,
                               max_epochs=tr.get("incremental_max_epochs"))
                row["reference_run_id"] = ref.run_id
                pd.DataFrame([row]).to_csv(res_p, mode="a", header=not res_p.exists(), index=False)
                log.info(f"{spec.run_id}: val OA {row['val_overall_accuracy']:.4f} ({row['wall_seconds'] / 60:.1f} min)")
    sub = pd.read_csv(res_p)
    ref = full.drop_duplicates("run_id").set_index("run_id")
    cmp_ = pd.DataFrame({
        "pair": sub.run_id, "model": sub.model, "weeks": sub.T_use, "n_bands": sub.variant.str[1:].astype(int),
        "OA_full": ref.loc[sub.reference_run_id, "val_overall_accuracy"].to_numpy() * 100,
        "OA_subset": sub.val_overall_accuracy.to_numpy() * 100,
        "F1_full": ref.loc[sub.reference_run_id, "val_macro_f1"].to_numpy(),
        "F1_subset": sub.val_macro_f1.to_numpy(),
        "min_full": ref.loc[sub.reference_run_id, "wall_seconds"].to_numpy() / 60,
        "min_subset": sub.wall_seconds.to_numpy() / 60})
    cmp_["dOA"] = cmp_.OA_subset - cmp_.OA_full
    cmp_["dF1"] = cmp_.F1_subset - cmp_.F1_full
    cmp_.round(4).to_csv(out / "comparison.csv", index=False)
    from scipy.stats import spearmanr

    rho = spearmanr(cmp_.OA_full, cmp_.OA_subset).correlation if len(cmp_) > 2 else np.nan
    speed = cmp_.min_full.sum() / cmp_.min_subset.sum()
    lines = [f"# Training-subset pilot ({args.fraction:.0%} of the training samples, {args.season} season)", "",
             f"- pairs compared: {len(cmp_)}",
             f"- OA difference subset - full: mean {cmp_.dOA.mean():+.2f} pp, range {cmp_.dOA.min():+.2f} to {cmp_.dOA.max():+.2f} pp",
             f"- macro-F1 difference: mean {cmp_.dF1.mean():+.4f}, range {cmp_.dF1.min():+.4f} to {cmp_.dF1.max():+.4f}",
             f"- Spearman rank correlation of OA across pairs: {rho:.3f}",
             f"- time: {cmp_.min_full.sum():.1f} min full vs {cmp_.min_subset.sum():.1f} min subset ({speed:.1f}x faster)",
             "", "```", cmp_.round(2).to_string(index=False), "```"]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
