#!/usr/bin/env python
"""Stage 09 - train every model of Experiments A-E in sequence (resumable).

    python scripts/09_train_models.py                        # all experiments, configured order (A, E, C, B, D)
    python scripts/09_train_models.py --experiments A        # one experiment
    python scripts/09_train_models.py --experiments A --seasons wet --models cnn2d --seeds 42

* Runs come from src/training/experiments.py (confirmed reductions: B every 2nd week, D every 2nd
  week with 1 seed). A configuration already trained for another experiment (same model, season,
  T', bands, seed, DoY stages) is NOT retrained: the existing result is recorded for this experiment.
* Each run: train on TRAIN, early stopping / model selection on VALIDATION; the TEST split is never
  read here (stage 11 evaluates selected models on test once).
* Experiment INC (incremental analysis: cumulative band sets x every week, all models) keeps ALL its
  artefacts apart under outputs/incremental_analysis/ (models/, results/, tensorboard/) and MLflow
  scc_incremental_analysis (src/training/layout.py); it never reuses A-E results. Its queue runs
  coarse-to-fine over weeks (1 and full, then every 4th, every 2nd, the rest), each run at most
  ``incremental_max_epochs`` (10) epochs.
* Several machines: launch with --seasons (scripts/train_season.sh). Each machine appends to its own
  outputs/results/runs@<host>.csv (merged when read); runs are claimed with models/<run_id>/.lock.
* --class-weighting trains every queued run with inverse-frequency class weights (run ids end in _cw).
* Results: outputs/results/runs@<host>.csv (one row per experiment x run), models/<run_id>/ (checkpoints,
  history, val metrics, val probabilities), MLflow data/mlruns (scc_exp<X>), TensorBoard
  outputs/tensorboard/scc_exp<X>/<run_id>.
* Resumable: finished runs are skipped; an interrupted run resumes from its last checkpoint.
  A run is claimed with models/<run_id>/.lock so several GPUs/machines can share the queue.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.common.config import ensure_dir, load_config, resolve
from src.common.logging_utils import get_logger
from src.common.progress import Progress, unit_event
from src.features.store import ProcessedStore
from src.training.experiments import coarse_to_fine, experiment_runs
from src.training.full_runner import DeviceCache, config_key, run_full, tune_rf
from src.training.layout import paths

RESULTS_DIR = "outputs/results"
MODELS = "models"


def claim(lock: Path, stale_minutes: float = 240) -> bool:
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        stale = time.time() - lock.stat().st_mtime > stale_minutes * 60
        try:                                   # same machine and the claiming process is gone -> stale now
            info = json.loads(lock.read_text())
            if info.get("host") == socket.gethostname():
                try:
                    os.kill(int(info["pid"]), 0)
                except ProcessLookupError:
                    stale = True
        except (OSError, ValueError, KeyError):
            pass
        if stale:
            lock.unlink(missing_ok=True)
            return claim(lock, stale_minutes)
        return False
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps({"host": socket.gethostname(), "pid": os.getpid(), "t": time.time()}))
    return True


def append_row(row: dict, results_dir: str = RESULTS_DIR) -> None:
    """One results file per machine: no concurrent appends to one CSV over NFS."""
    p = ensure_dir(results_dir) / f"runs@{socket.gethostname()}.csv"
    df = pd.DataFrame([row])
    if p.exists():                      # keep the column set stable when new columns appear
        old = pd.read_csv(p, nrows=0).columns.tolist()
        df = df.reindex(columns=list(dict.fromkeys(old + df.columns.tolist())))
        if df.columns.tolist() != old:
            full = pd.concat([pd.read_csv(p), df], ignore_index=True)
            full.to_csv(p.with_suffix(".tmp"), index=False)
            os.replace(p.with_suffix(".tmp"), p)
            return
    df.to_csv(p, mode="a", header=not p.exists(), index=False)


def done_rows(results_dir: str = RESULTS_DIR) -> pd.DataFrame:
    """Results of every machine merged."""
    files = sorted(resolve(results_dir).glob("runs*.csv")) if resolve(results_dir).exists() else []
    frames = [pd.read_csv(f) for f in files if f.stat().st_size > 0]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["experiment", "run_id", "config_key"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", nargs="+")
    ap.add_argument("--seasons", nargs="+")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--class-weighting", action="store_true", help="inverse-frequency class weights (run ids end in _cw)")
    ap.add_argument("--model-variant", default="", help="named variant from configs/models.yaml variants: (run ids end in _v<name>)")
    ap.add_argument("--list", action="store_true", help="only print the queue")
    ap.add_argument("--limit", type=int, help="stop after this many trained runs (smoke tests)")
    args = ap.parse_args()

    cfg = load_config()
    log = get_logger("09_train_models", per_host=True)
    tr = cfg["experiments"]["training"]
    ts = cfg["preprocessing"]["temporal"]["timesteps"]
    seeds = args.seeds or tr["seeds"]
    exps = args.experiments or tr["experiment_order"]
    # create the MLflow experiments once up front (avoids two machines creating the same one)
    from src.training.tracking import init_mlflow
    for e in exps:
        for k in range(5):
            try:
                init_mlflow(paths(e)["mlflow_stage"], dry_run=False)   # INC: configured fraction
                break
            except Exception:
                time.sleep(2 + k)
    queue = []
    for e in exps:
        runs = experiment_runs(e, ts, seeds, b_stride=tr["exp_b_stride"], d_stride=tr["exp_d_stride"],
                               d_seeds=args.seeds or tr["exp_d_seeds"],
                               inc_stride=tr.get("incremental_week_stride", 1),
                               inc_fraction=tr.get("incremental_train_fraction", 1.0),
                               e_fraction=tr.get("exp_e_train_fraction", 1.0))
        runs = [r for r in runs if (not args.seasons or r.season in args.seasons) and (not args.models or r.model in args.models)]
        from dataclasses import replace
        if args.class_weighting or tr.get("class_weighting"):
            runs = [replace(r, class_weighting=True) for r in runs]
        if args.model_variant:
            runs = [replace(r, model_variant=args.model_variant) for r in runs]
        # group by (season, T') so the processed cache and GPU arrays are reused
        if e == "INC":                                        # coarse-to-fine weeks, cache reused per (season, T')
            queue += sorted(runs, key=lambda r: (r.season, coarse_to_fine(r.T_use, ts[r.season]), r.T_use,
                                                 r.model, len(r.bands), r.seed))
        else:
            queue += sorted(runs, key=lambda r: (r.season, -r.T_use, r.model, r.seed, r.bands, r.variant))
    log.info(f"queue: {len(queue)} runs over experiments {exps}")
    if args.list:
        print(pd.DataFrame([r.as_dict() for r in queue]).groupby(["experiment", "model"]).size().unstack(fill_value=0))
        return
    prog = Progress("training", len(queue), group="Training",
                    meta={"experiments": exps, "seasons": args.seasons, "models": args.models,
                          "class_weighting": bool(args.class_weighting or tr.get("class_weighting"))})
    cache, stores, rf_best = DeviceCache(), {}, {}
    smoothing = cfg["preprocessing"]["smoothing"]
    n_trained = 0
    for spec in queue:
        if args.limit is not None and n_trained >= args.limit:
            break
        key = config_key(spec)
        lay = paths(spec.experiment, spec.train_fraction)
        done = done_rows(lay["results"])
        if ((done.experiment == spec.experiment) & (done.run_id == spec.run_id)).any():
            prog.step(spec.run_id)
            continue
        prev = done[done.config_key == key]
        if len(prev):                                             # trained for another experiment -> reuse
            row = prev.iloc[0].to_dict()
            row.update({**spec.as_dict(), "reused_from": prev.iloc[0]["run_id"]})
            append_row(row, lay["results"])
            log.info(f"{spec.run_id}: same configuration as {prev.iloc[0]['run_id']} -> result reused")
            prog.step(spec.run_id)
            continue
        run_dir = ensure_dir(Path(lay["models"]) / spec.run_id)
        lock = run_dir / ".lock"
        if not claim(lock):
            log.info(f"{spec.run_id}: claimed by another process, skipped")
            prog.step(spec.run_id)
            continue
        try:
            store = stores.setdefault(spec.season, ProcessedStore(spec.season, smoothing, log=log.info))
            rf_params = None
            if spec.model == "random_forest":
                p = resolve(MODELS) / f"rf_tuning_{spec.season}.json"
                if not p.exists():
                    t = tune_rf(store, cfg, ts[spec.season], tr["rf_tuning_train_subsample"], log=log.info)
                    p.write_text(json.dumps(t, indent=1, default=str))
                rf_params = json.loads(p.read_text())["best"]
            log.info(f"=== {spec.run_id} ({queue.index(spec) + 1}/{len(queue)})")
            prog.item(spec.run_id, "running", experiment=spec.experiment, model=spec.model, season=spec.season)
            unit_event("training", spec.run_id, "loading", experiment=spec.experiment)
            # INC and the subset variant of E: at most incremental_max_epochs epochs
            max_ep = tr.get("incremental_max_epochs") if spec.experiment == "INC" or spec.train_fraction < 1 else None
            row = run_full(spec, store, cfg, lay["models"], cache, rf_params=rf_params, log=log.info, max_epochs=max_ep)
            append_row(row, lay["results"])
            n_trained += 1
            unit_event("training", spec.run_id, "done", experiment=spec.experiment)
            prog.item(spec.run_id, "done", val_OA=row["val_overall_accuracy"], val_macro_f1=row["val_macro_f1"])
            prog.step(spec.run_id, message=f"{spec.run_id}: val OA {row['val_overall_accuracy']:.3f}, "
                                           f"macro-F1 {row['val_macro_f1']:.3f}")
            log.info(f"{spec.run_id}: val OA {row['val_overall_accuracy']:.4f} macro-F1 {row['val_macro_f1']:.4f} "
                     f"({row['wall_seconds'] / 60:.1f} min)")
        except Exception as e:
            log.error(f"{spec.run_id} failed: {e!r}")
            unit_event("training", spec.run_id, "failed", error=str(e)[:200])
            prog.item(spec.run_id, "failed", error=str(e)[:200])
            prog.step(spec.run_id)
            import traceback
            traceback.print_exc()
        finally:
            lock.unlink(missing_ok=True)
    prog.finish()


if __name__ == "__main__":
    main()
