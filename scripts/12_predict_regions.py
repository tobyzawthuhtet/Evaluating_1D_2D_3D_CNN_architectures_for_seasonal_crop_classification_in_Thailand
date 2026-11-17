#!/usr/bin/env python
"""Stage 12 - seasonal crop maps for the inference sample sites (brief Part 20).

    python scripts/12_predict_regions.py                                   # all instances x sites x models
    python scripts/12_predict_regions.py --instances hot_2022 --sites site_Chainat --models cnn2d random_forest
    python scripts/12_predict_regions.py --experiment INC --early-season     # early- vs full-season pairs (stage 17)

For every season instance (cool/hot/wet 2022, 2023), every site of configs/experiments.yaml
inference.sites (15 km x 15 km) and every Experiment A model of that season, every pixel is predicted
from its own 8 x 8 patch with exactly the training preprocessing (src/evaluation/region_predict.py).

Outputs: outputs/predictions/<instance>/<site>/
  <model>.tif        uint8 band 1 original, band 2 crop-constrained (Unknown Crops -> most likely crop)
  <model>_conf.tif   float32 max probability, margin (top1 - top2)
  <model>.json       held-out (val + test partition) metrics vs the reference labels, area shares
  <model>__{orig,cons,pmax,margin}.png   EPSG:4326 quick-looks for the dashboard (bounds.json)
  valid.tif, reference.tif/.png, partition.tif/.png, site.json, bounds.json
Written locally, then published to the NAS with SHA-256 checks. Resumable (finished models are
skipped); an (instance, site) is claimed with a lock file, so several machines can share the work.
"""
from __future__ import annotations

import argparse
import os
import shutil
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# rasterio (GDAL) before pyarrow (via pandas): same heap-corruption guard as scripts/03_harmonize_labels.py
import rasterio  # noqa: F401  (import order)
import pandas as pd

from src.common.config import ensure_dir, load_config, resolve
from src.common.logging_utils import get_logger
from src.common.progress import Progress, unit_event
from src.common.safe_io import local_scratch, publish
from src.evaluation.loader import run_spec
from src.evaluation.region_predict import model_key, predict_site

OUT = "outputs/predictions"
STALE_S = 6 * 3600


def load_runs(experiment: str) -> pd.DataFrame:
    from src.training.layout import paths

    fs = sorted(resolve(paths(experiment)["results"]).glob("runs*.csv"))
    r = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    r = r[r.experiment == experiment]
    if "reused_from" in r:
        r = r[r.reused_from.isna()]
    r = r.drop_duplicates("run_id", keep="last")
    return r[r.run_dir.map(lambda d: (Path(d) if Path(str(d)).is_absolute() else resolve(d)).exists())]


def claim(lock: Path) -> bool:
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{socket.gethostname()} {os.getpid()}".encode())
        os.close(fd)
        return True
    except FileExistsError:
        if time.time() - lock.stat().st_mtime > STALE_S:
            lock.unlink(missing_ok=True)
            return claim(lock)
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", default="A")
    ap.add_argument("--instances", nargs="+")
    ap.add_argument("--sites", nargs="+")
    ap.add_argument("--models", nargs="+", help="model keys, e.g. cnn2d cnn3d_vreg random_forest")
    ap.add_argument("--force", action="store_true", help="re-predict finished models")
    ap.add_argument("--early-season", action="store_true",
                    help="INC only: per season x model the early-season run(s) of configs/experiments.yaml early_season "
                         "(optimal_only: the optimal bands + weeks pair only; else the all-band runs at the early week and "
                         "the full season); map keys <model>[_vreg]_inc_T<weeks>")
    args = ap.parse_args()

    import torch

    cfg = load_config()
    log = get_logger("12_predict_regions", per_host=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    instances = args.instances or cfg["experiments"]["study"]["season_instances"]
    sites = [s for s in cfg["experiments"]["inference"]["sites"] if not args.sites or s["name"] in args.sites]
    runs = load_runs(args.experiment)
    if args.early_season:
        if args.experiment != "INC":
            sys.exit("--early-season maps the incremental-analysis models: use --experiment INC")
        es = cfg["experiments"]["early_season"]
        early = es["weeks"]
        ts = cfg["preprocessing"]["temporal"]["timesteps"]
        bands = es.get("bands") or {}
        is_early = lambda r: (r["variant"] == f"b{bands.get(r['season'], {}).get(r['model'], 6)}"     # optimal early pair
                              and int(r["T_use"]) == early[r["season"]][r["model"]])
        is_full = lambda r: es.get("full_season_maps", True) and r["variant"] == "b6" and int(r["T_use"]) == ts[r["season"]]
        keep = runs.apply(lambda r: is_early(r) or is_full(r), axis=1)
        if not args.instances and es.get("instances"):
            instances = es["instances"]
        runs = runs[keep]
    runs["model_key"] = [model_key(run_spec(r)) for _, r in runs.iterrows()]
    if args.models:
        runs = runs[runs.model_key.isin(args.models)]
    total = sum(len(runs[runs.season == i.split("_")[0]]) for i in instances) * len(sites)
    log.info(f"{len(instances)} instances x {len(sites)} sites; {len(runs)} models; {total} maps; device {dev}")
    prog = Progress("inference", total=total, meta={"instances": instances, "sites": [s["name"] for s in sites]})
    for iid in instances:
        season_runs = runs[runs.season == iid.split("_")[0]]
        for site in sites:
            unit = f"{iid}/{site['name']}"
            remote = ensure_dir(f"{OUT}/{iid}/{site['name']}")
            done = set() if args.force else {k for k in season_runs.model_key if (remote / f"{k}.json").exists()}
            if done >= set(season_runs.model_key):
                prog.step(unit, n=len(season_runs), message="already done")
                continue
            lock = remote / ".lock"
            if not claim(lock):
                log.info(f"{unit}: claimed by another process ({lock.read_text() if lock.exists() else '?'}) - skipped")
                continue
            local = ensure_dir(local_scratch() / "predictions" / iid / site["name"])
            try:
                unit_event("inference", unit, "running")
                for f in ("valid.tif", "site.json"):              # per-site layers already on the NAS
                    if (remote / f).exists() and not (local / f).exists():
                        shutil.copy2(remote / f, local / f)

                def on_model(k, rec, _unit=unit, _local=local, _remote=remote):
                    for f in sorted(_local.glob(f"{k}[._]*")):    # <k>.tif, <k>_conf.tif, <k>__*.png, <k>.json last
                        if f.name != f"{k}.json":
                            publish(f, _remote / f.name)
                    publish(_local / f"{k}.json", _remote / f"{k}.json")
                    os.utime(lock)
                    prog.step(f"{_unit}/{k}")
                    unit_event("inference", f"{_unit}/{k}", "done",
                               oa=rec["metrics_heldout"].get("overall_accuracy"))

                predict_site(iid, site, season_runs, cfg, local, dev, log=log.info, skip=done, on_model=on_model)
                for f in local.iterdir():                          # per-site layers
                    if f.is_file() and not (remote / f.name).exists():
                        publish(f, remote / f.name)
                prog.step(unit, n=len(done), message="skipped finished models") if done else None
                unit_event("inference", unit, "done")
                shutil.rmtree(local, ignore_errors=True)
            except Exception as e:
                unit_event("inference", unit, "failed", error=repr(e))
                log.exception(f"{unit}: failed")
                prog.fail(f"{unit}: {e!r}")
                raise
            finally:
                lock.unlink(missing_ok=True)
    prog.finish()


if __name__ == "__main__":
    main()
