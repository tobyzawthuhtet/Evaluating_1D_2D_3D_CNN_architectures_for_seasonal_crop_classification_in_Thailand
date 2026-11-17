#!/usr/bin/env python
"""Stage 11 - evaluate trained models ONCE on the held-out TEST blocks.

    python scripts/11_evaluate.py                       # Experiment A, all seasons with finished runs
    python scripts/11_evaluate.py --experiments A E --seasons wet
    python scripts/11_evaluate.py --experiments INC     # incremental analysis -> outputs/incremental_analysis/results

* Models were selected on VALIDATION only (best epoch by val macro-F1; RF settings by val macro-F1).
  This stage reads the test split for the first time; nothing here feeds back into training.
* The test inputs are preprocessed exactly like train/val (truncate -> fill -> zero-phase smoothing ->
  TRAIN statistics), via the same cache (``ensure(T, splits=(train, val, test))``).
* Every model of a season is scored on the SAME test anchors (common evaluation target: the anchor
  pixel of each 8x8 patch), so model comparisons are matched.
* Metrics (brief Part 15): OA, balanced accuracy, macro P/R/F1, weighted F1, per-class P/R/F1,
  confusion matrix, inference time. Written to outputs/results/test_metrics.csv,
  outputs/results/test/<run_id>.json, confusion figures in outputs/figures/test/, and logged into
  each run's MLflow record (test_* metrics, test/confusion_matrix_test.png).
* Comparison with the manuscript Table 3.1 OA (reference values from the brief, not targets).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.common.config import ensure_dir, load_config, resolve
from src.common.logging_utils import get_logger
from src.evaluation.metrics import classification_metrics, flat_metrics
from src.features.patches import BANDS
from src.features.phenology import STAGES
from src.features.store import GPUData, ProcessedStore
from src.models.networks import INPUT_KIND, apply_variant, build_model

OUT = "outputs/results"


def load_results(out: str = OUT) -> pd.DataFrame:
    fs = sorted(resolve(out).glob("runs*.csv")) if resolve(out).exists() else []
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def predict_run(row, store: ProcessedStore, cfg, X, D, y, dev) -> tuple[np.ndarray, float]:
    """Test-set probabilities of one run, via the shared loader (src/evaluation/loader.py)."""
    from src.evaluation.loader import load_predictor

    t0 = time.time()
    predict, _ = load_predictor(row, cfg, len(store.class_names), dev)
    return predict(X, D), time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", nargs="+", default=["A"])
    ap.add_argument("--seasons", nargs="+", default=["cool", "hot", "wet"])
    ap.add_argument("--force", action="store_true", help="re-evaluate runs already evaluated")
    args = ap.parse_args()

    import mlflow
    import torch

    from src.evaluation.preview import confusion_figure
    from src.training.tracking import init_mlflow

    from src.training.layout import paths

    roots = {paths(e)["results"] for e in args.experiments}
    if len(roots) > 1:
        sys.exit("evaluate the incremental analysis (INC) separately from A-E")
    lay = paths(args.experiments[0])
    OUT_ = lay["results"]
    cfg = load_config()
    log = get_logger("11_evaluate", per_host=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = load_results(OUT_)
    if res.empty:
        sys.exit("no training results yet")
    res = res[res.experiment.isin(args.experiments) & res.season.isin(args.seasons)]
    res = res[res.get("reused_from").isna()] if "reused_from" in res else res     # evaluate trained models once
    out = ensure_dir(OUT_)
    jdir, fdir = ensure_dir(f"{OUT_}/test"), ensure_dir(f"{lay['figures']}/test")
    done = pd.read_csv(out / "test_metrics.csv") if (out / "test_metrics.csv").exists() else pd.DataFrame(columns=["run_id"])
    rows = []
    init_mlflow("expA", dry_run=False)
    smoothing = cfg["preprocessing"]["smoothing"]
    for (season, T), grp in res.groupby(["season", "T_use"]):
        store = ProcessedStore(season, smoothing, log=log.info)
        store.ensure(int(T), splits=("train", "val", "test"))
        X, D = store.processed(int(T), "test")
        X = np.asarray(X)
        y = store.labels("test")
        log.info(f"{season} T={T}: {len(y):,} test anchors, {len(grp)} models")
        for _, row in grp.iterrows():
            if row["run_id"] in set(done.run_id) and not args.force:
                continue
            probs, secs = predict_run(row, store, cfg, X, D, y, dev)
            m = classification_metrics(y, probs.argmax(1), store.class_names)
            (jdir / f"{row['run_id']}.json").write_text(json.dumps(m, indent=1, default=float))
            fig = confusion_figure(np.asarray(m["confusion_matrix"]), store.class_names,
                                   f"{row['run_id']} - TEST\nOA {m['overall_accuracy']:.3f}  macro-F1 {m['macro_f1']:.3f}")
            fig.savefig(fdir / f"{row['run_id']}_confusion_test.png", dpi=150)
            try:                                               # attach to the run's MLflow record
                with mlflow.start_run(run_id=row["mlflow_run_id"]):
                    mlflow.log_metrics({k: v for k, v in flat_metrics(m, "test").items() if v == v})
                    mlflow.log_metric("inference_seconds_test", secs)
                    mlflow.log_figure(fig, "test/confusion_matrix_test.png")
            except Exception as e:
                log.warning(f"{row['run_id']}: MLflow logging failed ({e!r})")
            import matplotlib.pyplot as plt
            plt.close(fig)
            r = {"experiment": row["experiment"], "run_id": row["run_id"], "model": row["model"], "season": season,
                 "T_use": int(T), "n_test": len(y), "inference_seconds_test": secs,
                 **{k: m[k] for k in ("overall_accuracy", "balanced_accuracy", "macro_precision", "macro_recall",
                                      "macro_f1", "weighted_f1")},
                 **{f"f1_{k.replace(' ', '_')}": v["f1"] for k, v in m["per_class"].items()},
                 **{f"recall_{k.replace(' ', '_')}": v["recall"] for k, v in m["per_class"].items()},
                 "val_overall_accuracy": row["val_overall_accuracy"], "val_macro_f1": row["val_macro_f1"]}
            rows.append(r)
            r.update({"bands": row["bands"], "variant": row.get("variant"), "model_variant": row.get("model_variant")})
            log.info(f"{row['run_id']}: TEST OA {m['overall_accuracy']:.4f} macro-F1 {m['macro_f1']:.4f} "
                     f"(val OA {row['val_overall_accuracy']:.4f})")
        del X
    if rows:
        # re-read: evaluation jobs for other seasons may have written the table since this job started
        if (out / "test_metrics.csv").exists():
            done = pd.read_csv(out / "test_metrics.csv")
        allr = pd.concat([done, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("run_id", keep="last")
        allr.to_csv(out / "test_metrics.csv", index=False)
    if not (out / "test_metrics.csv").exists():
        return
    allr = pd.read_csv(out / "test_metrics.csv")
    a = allr[allr.experiment == "A"]
    if len(a):
        tab = a.pivot_table(index="model", columns="season", values="overall_accuracy")
        ref = pd.DataFrame(cfg["experiments"]["manuscript_table_3_1"]).T
        cmp_ = tab.join(ref.add_prefix("manuscript_"), how="outer")
        cmp_.to_csv(out / "expA_test_vs_manuscript.csv")
        log.info("Experiment A - test OA vs manuscript Table 3.1:\n" + cmp_.round(3).to_string())


if __name__ == "__main__":
    main()
