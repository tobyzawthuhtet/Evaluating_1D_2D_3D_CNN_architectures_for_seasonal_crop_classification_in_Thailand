#!/usr/bin/env python
"""Stage 05 - weekly last-valid-observation composites (S2 indices, S1 backscatter).

One GeoTIFF per (sensor, season instance, week) on the common grid:
  data/interim/weekly/s2/<instance>/w<NN>.tif   NDVI, EVI, SAVI, NDWI (x1e4), obs_day
  data/interim/weekly/s1/<instance>/w<NN>.tif   VV, VH (dB x100), obs_day, pass (1 asc, 2 desc)
int16, nodata -32768. obs_day = days since the week start of the observation used.
Finished weeks are skipped (resumable); per-week statistics go to
outputs/diagnostics/weekly/<sensor>_weekly_stats.csv.

Several machines can run the same sensor at once (the project folder is on the
NAS): a week is claimed with an exclusive lock file ``w<NN>.lock`` next to its
output, so no week is processed twice. A live run touches its lock after every
scene; a lock untouched for --stale-minutes with no output is treated as
abandoned (crashed / frozen machine) and re-claimed. Weeks claimed by another
run are re-checked until they are written or become stale, so a run only exits
when every week is written or held by a live run that finished its own share.

--test-window X Y SIZE  runs on a SIZE x SIZE px sub-grid centred on (X, Y) (grid CRS)
and writes to data/interim/weekly_test/.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from contextlib import contextmanager
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

os.environ.setdefault("GDAL_NUM_THREADS", "1")
os.environ.setdefault("OPJ_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from rasterio import Affine
from rasterio.features import rasterize

from src.common.aoi import get_aoi_and_grid
from src.common.config import ensure_dir, load_config, resolve
from src.common.grid import Grid
from src.common.logging_utils import get_logger
from src.common.progress import Progress, unit_event
from src.preprocessing import weekly_composite as wc

CAT = "data/interim/catalogue"
STAGE = {"s2": "optical_preprocessing", "s1": "sar_preprocessing"}
DEC = 10   # AOI coverage statistics on every 10th pixel


def sub_grid(grid: Grid, x: float, y: float, size: int) -> Grid:
    c = int((x - grid.xmin) // grid.res) - size // 2
    r = int((grid.ymax - y) // grid.res) - size // 2
    return Grid(grid.crs, grid.res, grid.xmin + c * grid.res, grid.ymax - r * grid.res, size, size)


@contextmanager
def _scene_events(stage: str, sc: pd.Series, meta: dict, **extra):
    """Live per-scene status for the dashboard map (loading -> done | failed)."""
    unit = Path(sc["path"]).name
    week = f"{meta['instance']}/w{meta['week']:02d}"
    unit_event(stage, unit, "loading", week=week, **extra)
    try:
        yield
    except Exception as e:
        unit_event(stage, unit, "failed", week=week, error=str(e)[:200], **extra)
        raise
    unit_event(stage, unit, "done", week=week, **extra)


def claim(out: Path, stale_minutes: float) -> bool:
    """Atomically claim a week (O_EXCL lock file on the shared NAS)."""
    lock = out.with_suffix(".lock")
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                age_min = (time.time() - lock.stat().st_mtime) / 60
            except FileNotFoundError:
                continue
            if age_min > stale_minutes and not out.exists():
                lock.unlink(missing_ok=True)      # abandoned by a crashed run
                continue
            return False
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps({"host": socket.gethostname(), "pid": os.getpid(), "t": time.time()}))
        return True
    return False


def run_week(sensor: str, grid: Grid, scenes: pd.DataFrame, week_start, out_path: str, cfg: dict,
             aoi_small: np.ndarray, meta: dict) -> dict:
    t0 = time.time()
    pre = cfg["preprocessing"]
    scenes = scenes.sort_values("sensing_time")
    per_scene = []
    if sensor == "s2":
        comp = wc.Composite(grid, 4, extra=1)
        s2c = cfg["data_sources"]["sentinel2"]
        for _, sc in scenes.iterrows():
            with _scene_events(STAGE[sensor], sc, meta, tile=sc["tile"]):
                per_scene.append(wc.s2_scene_into(comp, sc, week_start, pre["optical"],
                                                  s2c["boa_offset_cutover_baseline"], s2c["boa_offset"]))
            Path(out_path).with_suffix(".lock").touch()          # keep the claim fresh
        data, desc = comp.data, wc.S2_BANDS + ["obs_day"]
    else:
        comp = wc.LinearComposite(grid)
        for _, sc in scenes.iterrows():
            with _scene_events(STAGE[sensor], sc, meta, orbit_pass=sc["pass"]):
                per_scene.append(wc.s1_scene_into(comp, sc, week_start, pre["sar"], cfg["data_sources"]["sentinel1"]))
            Path(out_path).with_suffix(".lock").touch()          # keep the claim fresh
        data, desc = comp.to_int16_db(), wc.S1_BANDS + ["obs_day", "pass"]
        del comp
    valid = data[0] != wc.NODATA
    tags = {**meta, "sensor": sensor, "week_start": str(pd.Timestamp(week_start).date()),
            "n_scenes": len(scenes), "scenes": ";".join(Path(p).name for p in scenes["path"]),
            "rule": "last valid observation per pixel within the 7-day bin"}
    wc.write_composite(out_path, grid, data, desc, tags)
    a = aoi_small.astype(bool)
    v = valid[::DEC, ::DEC][: a.shape[0], : a.shape[1]]
    stats = {**meta, "sensor": sensor, "n_scenes": len(scenes), "host": socket.gethostname(),
             "valid_frac_aoi": float(v[a].mean()) if a.any() else np.nan,
             "valid_frac_grid": float(valid.mean()), "seconds": round(time.time() - t0, 1)}
    for b in range(len(desc) - (1 if sensor == "s2" else 2)):
        x = data[b][valid][::97]
        if x.size:
            stats[f"{desc[b]}_p50"] = float(np.median(x))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sensor", choices=["s2", "s1"], required=True)
    ap.add_argument("--instances", nargs="+")
    ap.add_argument("--weeks", nargs="+", type=int)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--test-window", nargs=3, type=float, metavar=("X", "Y", "SIZE"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--stale-minutes", type=float, default=30.0,
                    help="re-claim week locks not touched for this long (live runs touch them every scene)")
    args = ap.parse_args()

    cfg = load_config()
    log = get_logger(f"05_{args.sensor}_weekly", per_host=True)
    aoi, grid = get_aoi_and_grid(cfg)
    root = "data/interim/weekly"
    if args.test_window:
        x, y, size = args.test_window
        grid = sub_grid(grid, x, y, int(size))
        root = "data/interim/weekly_test"
        STAGE[args.sensor] += "_test"     # keep test runs off the live dashboard
    aoi_small = rasterize([(g, 1) for g in aoi.to_crs(grid.crs).geometry],
                          out_shape=((grid.height + DEC - 1) // DEC, (grid.width + DEC - 1) // DEC),
                          transform=grid.transform * Affine.scale(DEC), dtype="uint8")
    cat = pd.read_parquet(resolve(CAT) / f"{args.sensor}_scenes.parquet").dropna(subset=["instance"])
    instances = args.instances or cfg["experiments"]["study"]["season_instances"]
    cov = pd.read_csv(resolve(CAT) / "weekly_coverage.csv")
    tasks = []
    n_locked = 0
    for iid in instances:
        weeks = sorted(cov.loc[cov.instance == iid, "week"].unique())
        for w in weeks:
            if args.weeks and w not in args.weeks:
                continue
            out = ensure_dir(f"{root}/{args.sensor}/{iid}") / f"w{w:02d}.tif"
            sc = cat[(cat.instance == iid) & (cat.week == w)]
            if out.exists() and not args.force:
                continue
            if sc.empty:
                log.warning(f"{iid} w{w:02d}: no {args.sensor} scenes - week left empty (gap-filled later)")
                continue
            if out.with_suffix(".lock").exists() and not args.force:
                n_locked += 1             # claimed by another run (checked again at submit time)
            tasks.append((iid, w, sc, sc["week_start"].iloc[0], str(out)))
    workers = args.workers or (12 if args.sensor == "s2" else 8)
    log.info(f"{len(tasks)} weeks to do ({n_locked} currently claimed by another run) with {workers} workers "
             f"on {socket.gethostname()}, grid {grid.width}x{grid.height}")
    prog = Progress(STAGE[args.sensor], len(tasks), group="Feature calculation",
                    meta={"sensor": args.sensor, "test": bool(args.test_window), "workers": workers,
                          "n_scenes": int(sum(len(t[2]) for t in tasks))})
    rows = []
    pending = list(tasks)
    running = {}
    with ProcessPoolExecutor(workers) as ex:
        deferred: dict[str, tuple] = {}            # claimed by another run -> re-check later

        def try_submit(task) -> bool:
            iid, w, sc, ws, out = task
            key = f"{iid}/w{w:02d}"
            if Path(out).exists() and not args.force:
                deferred.pop(key, None)
                prog.item(key, "done", note="written by another run")
                prog.step(key)
                return False
            if not claim(Path(out), args.stale_minutes):
                if key not in deferred:
                    prog.item(key, "claimed_elsewhere")
                deferred[key] = task
                return False
            if deferred.pop(key, None) is not None:
                log.info(f"{key}: re-claimed an abandoned week")
            prog.item(key, "running", n_scenes=len(sc), started=time.time(), host=socket.gethostname())
            running[ex.submit(run_week, args.sensor, grid, sc, ws, out, cfg, aoi_small,
                              {"instance": iid, "week": w})] = (key, out)
            return True

        def submit_next():
            while pending and len(running) < workers:
                try_submit(pending.pop(0))
            if not pending and len(running) < workers:
                for task in list(deferred.values()):
                    if len(running) >= workers:
                        break
                    try_submit(task)

        submit_next()
        while running or deferred:
            if not running:
                prog.state["message"] = f"waiting for {len(deferred)} week(s) held by other runs"
                time.sleep(60)
                submit_next()
                continue
            done, _ = wait(list(running), timeout=120, return_when=FIRST_COMPLETED)
            for f in done:
                key, out = running.pop(f)
                Path(out).with_suffix(".lock").unlink(missing_ok=True)
                try:
                    st = f.result()
                except Exception as e:
                    log.error(f"{key} failed: {e!r}")
                    prog.item(key, "failed", error=str(e)[:200])
                    prog.step(key)
                    continue
                rows.append(st)
                prog.item(key, "done", valid_frac=st["valid_frac_aoi"], n_scenes=st["n_scenes"],
                          seconds=st["seconds"], host=st["host"])
                prog.step(key, message=f"{key}: {st['n_scenes']} scenes, {st['valid_frac_aoi']:.0%} of AOI valid")
                log.info(f"{key}: {st['n_scenes']} scenes, valid AOI {st['valid_frac_aoi']:.1%}, {st['seconds']} s")
            submit_next()
    n_fail = sum(1 for it in prog.state["items"].values() if it["status"] == "failed")
    if rows:
        d = ensure_dir("outputs/diagnostics/weekly" + ("_test" if args.test_window else ""))
        p = d / f"{args.sensor}_weekly_stats.csv"
        new = pd.DataFrame(rows)
        if p.exists():             # several hosts may append; last write per week wins
            old = pd.read_csv(p)
            new = pd.concat([old, new]).drop_duplicates(["instance", "week"], keep="last")
        new.sort_values(["instance", "week"]).to_csv(p, index=False)
    prog.finish("failed" if n_fail else "done", f"{len(rows)} weeks written, {n_fail} failed")


if __name__ == "__main__":
    main()
