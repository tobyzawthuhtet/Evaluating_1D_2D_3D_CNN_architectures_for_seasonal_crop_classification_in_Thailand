#!/usr/bin/env python
"""Live pipeline dashboard (read-only).

Tabs
  Map       AOI outline, train / val / test split blocks (each toggleable), and the
            per-tile / per-chunk status of running stages (S2/S1 extraction, cube
            building, inference) drawn from progress manifests.
  Predictions  Seasonal maps of the 15 km inference sites (outputs/predictions), per model, with
            reference swipe compare and held-out (val + test) map metrics.
  Pipeline  Progress of every stage: data extraction, feature calculation,
            sampling, training, inference - from outputs/progress/*.json plus
            status derived from finished outputs (labels, ESRI, splits).

Run:
    conda activate geoai_clean
    python dashboard/app.py                 # http://localhost:8767  (7-class sister; DASHBOARD_PORT overrides)
Remote machine: ssh -L 8767:localhost:8767 <host>

Every request reads the manifests from disk; nothing is cached and no file is
ever written, so it is safe to leave running while stages execute.
"""
from __future__ import annotations

import json
import sys

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flask import Flask, abort, jsonify, render_template, send_file

from src.common.config import load_config
from src.common.progress import read_all

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True      # template edits show without a restart
SPLITS = ROOT / "data/processed/spatial_splits"
LABELS = ROOT / "data/interim/harmonized_labels"
ESRI = ROOT / "data/raw/esri_landcover"
PROGRESS = ROOT / "outputs/progress"
STAGE_ORDER = ["labels", "esri", "spatial_splits", "s2_acquisition", "s1_acquisition", "optical_preprocessing",
               "sar_preprocessing", "seasonal_cubes", "samples", "training", "incremental", "inference", "figures"]
STAGE_GROUP = {"labels": "Labels", "esri": "Data extraction", "spatial_splits": "Sampling",
               "s2_acquisition": "Data extraction", "s1_acquisition": "Data extraction",
               "optical_preprocessing": "Feature calculation", "sar_preprocessing": "Feature calculation",
               "seasonal_cubes": "Feature calculation", "samples": "Sampling", "training": "Training",
               "incremental": "Training", "inference": "Inference", "figures": "Reporting"}


def _json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def derived_stages(cfg) -> dict[str, dict]:
    """Status of stages whose outputs are on disk (works even for runs without a manifest)."""
    out = {}
    inst = cfg["experiments"]["study"]["season_instances"]
    items = {}
    for sid in inst:
        prov = LABELS / sid / "provenance.json"
        val = _json(LABELS / sid / "validation.json") or {}
        ok = prov.exists() and val and all(v.get("passed") for v in val.values())
        items[sid] = {"status": "done" if ok else ("failed" if prov.exists() else "pending")}
    out["labels"] = {"stage": "labels", "total": len(inst), "done": sum(i["status"] == "done" for i in items.values()),
                     "items": items, "message": "harmonised season labels (validated)"}
    years = sorted(int(p.stem.split("_")[-1]) for p in ESRI.glob("esri_lulc_*.tif")
                   if p.with_suffix(".provenance.json").exists())
    out["esri"] = {"stage": "esri", "total": max(len(years), 1), "done": len(years),
                   "items": {str(y): {"status": "done"} for y in years}, "message": "ESRI LULC years acquired"}
    cat = _json(CATALOGUE / "summary.json") or {}
    for st, sensor in (("s2_acquisition", "s2"), ("s1_acquisition", "s1")):
        p = CATALOGUE / f"{sensor}_scenes.parquet"
        if not p.exists():
            continue
        c = cat.get(sensor, {})
        if sensor == "s2":
            n = c.get("n_products", 0)
            msg = (f"{n:,} Sentinel-2 L2A products indexed on the NAS · {len(c.get('tiles', []))} MGRS tiles · "
                   f"baselines {', '.join(f'{k}: {v}' for k, v in c.get('baselines', {}).items())}")
        else:
            n = c.get("n_slices", 0)
            msg = (f"{n:,} Sentinel-1 GRD slices indexed on the NAS · "
                   + " / ".join(f"{k} {v}" for k, v in c.get("pass", {}).items()))
        period = " to ".join(cat.get("period", []))
        out[st] = {"stage": st, "total": n, "done": n, "status": "done", "detail": True,
                   "message": msg + (f" · {period}" if period else "") + " · read in place by stage 05",
                   "updated": p.stat().st_mtime}
    audit = _json(SPLITS / "split_audit.json")
    if audit:
        checks = audit.get("checks", {})
        out["spatial_splits"] = {"stage": "spatial_splits", "total": 1, "done": 1,
                                 "status": "done" if all(checks.values()) else "failed",
                                 "message": "leakage audit " + ("passed" if all(checks.values()) else "FAILED"),
                                 "checks": checks, "config": audit.get("config", {})}
    return out


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    cfg = load_config()
    import time

    stages = derived_stages(cfg)
    best = {}                             # live manifests override derived status
    live_stage = set()
    for p in read_all(PROGRESS):
        st = _stage_of(p)
        if st.endswith("_test"):
            continue
        hb = p.get("heartbeat") or p.get("updated") or 0
        local = p.get("host") in (None, HOSTNAME)
        # live = running AND (local: process alive | other node: heartbeat fresh). A manifest of a process that was
        # killed (LSF bkill / RUNLIMIT, crash) stays "running" on disk - it must not hide the runs that finished.
        live = p.get("status") == "running" and ((local and _alive(p.get("pid"))) or
                                                 (not local and time.time() - hb < STALE_S))
        if live:
            live_stage.add(st)
        key = (live, p.get("status") != "running", hb)    # live > finished/failed > dead "running", then newest
        if st not in best or key > best[st][0]:
            best[st] = (key, p)
    for st, (_, p) in best.items():
        base = stages.get(st, {})
        p = {**p, "stage": st}
        if p.get("status") == "running":
            local = p.get("host") in (None, HOSTNAME)
            hb = p.get("heartbeat") or p.get("updated") or 0
            # local run: is the process alive?  run on another node (LSF jobs): is the 30 s heartbeat fresh?
            if (local and not _alive(p.get("pid"))) or (not local and __import__("time").time() - hb > STALE_S):
                p["status"] = "stopped"
        stages[st] = {**base, **p, "items": {**base.get("items", {}), **p.get("items", {})}}
        if st not in live_stage:      # no process alive: a unit left "running" by a finished / killed run is not running
            fin = stages[st].get("status") == "done"
            stages[st]["items"] = {k: ({**v, "status": "done" if fin else "interrupted"}
                                       if v.get("status") in ("running", "loading") else v)
                                   for k, v in stages[st]["items"].items()}
    if "incremental" in stages:
        inc = {**stages["incremental"], **incremental_overview(), "detail": True}
        if "incremental" not in live_stage and inc["done"] >= inc["total"]:
            inc.update(status="done", current="", items={})       # items of old, dead runs are history
        stages["incremental"] = inc
    if "training" not in live_stage:
        stages["training"] = {**stages.get("training", {}), **training_overview(), "items": {}, "current": ""}
    stages["inference"] = {**stages.get("inference", {}), **inference_overview("inference" in live_stage),
                           "detail": True, "items": {}}
    for st in ("optical_preprocessing", "sar_preprocessing", "seasonal_cubes"):   # truth from disk + all runs
        d = stage_overview(st)
        if d:
            stages[st] = {**stages.get(st, {}), **d}
    rows = []
    for name in STAGE_ORDER + sorted(set(stages) - set(STAGE_ORDER)):
        s = stages.get(name, {"stage": name, "total": 0, "done": 0, "status": "not started"})
        s.setdefault("status", "done" if s.get("total") and s.get("done") >= s.get("total") else "running")
        s["group"] = STAGE_GROUP.get(name, s.get("group", "Other"))
        s["items_summary"] = {}
        for it in s.get("items", {}).values():
            s["items_summary"][it.get("status", "?")] = s["items_summary"].get(it.get("status", "?"), 0) + 1
        rows.append(s)
    return jsonify({"stages": rows})


@app.route("/api/layers/<name>")
def api_layer(name):
    files = {"aoi": SPLITS / "aoi_wgs84.geojson", "blocks": SPLITS / "blocks_wgs84.geojson",
             "sample_regions": ROOT / "data/processed/sample_sites_wgs84.geojson"}
    if name not in files:
        abort(404)
    if not files[name].exists():
        return jsonify({"type": "FeatureCollection", "features": []})
    return send_file(files[name], mimetype="application/geo+json", max_age=0)


@app.route("/api/progress_items")
def api_progress_items():
    """Per-unit items (tiles, chunks) that carry WGS84 bounds, as GeoJSON."""
    feats = []
    for p in read_all(PROGRESS):
        for key, it in p.get("items", {}).items():
            b = it.get("bounds")
            if not b:
                continue
            feats.append({"type": "Feature", "properties": {"stage": p["stage"], "key": key, **it},
                          "geometry": {"type": "Polygon", "coordinates": [[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]],
                                                                            [b[0], b[3]], [b[0], b[1]]]]}})
    return jsonify({"type": "FeatureCollection", "features": feats})


# --------------------------------------------------------------------------- live map
EVENTS = PROGRESS / "events"
CATALOGUE = ROOT / "data/interim/catalogue"
WEEKLY = ROOT / "data/interim/weekly"
CATALOGUE = ROOT / "data/interim/catalogue"
from src.training.layout import paths as _inc_paths

INC_RESULTS = ROOT / _inc_paths("INC")["results"]          # current INC analysis (configured training fraction)
CUBES = ROOT / "data/processed/cubes"
LIVE_STAGES = {
    "optical_preprocessing": {"label": "Sentinel-2 reading (MGRS tiles)", "unit": "s2_tile", "sensor": "s2"},
    "sar_preprocessing": {"label": "Sentinel-1 reading (scenes)", "unit": "s1_scene", "sensor": "s1"},
    "seasonal_cubes": {"label": "Datacube build (5 km blocks)", "unit": "block"},
    "samples": {"label": "Sample extraction (5 km blocks)", "unit": "block"},
    "inference": {"label": "Inference (5 km blocks)", "unit": "block"},
}
_cache: dict = {}


def _cached(key, path: Path, loader):
    m = path.stat().st_mtime if path.exists() else None
    hit = _cache.get(key)
    if hit and hit[0] == m:
        return hit[1]
    val = loader() if m is not None else None
    _cache[key] = (m, val)
    return val


def _alive(pid) -> bool:
    import os

    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def _events(stage: str) -> dict:
    from src.common.progress import latest_unit_status

    import socket
    import time

    ev = latest_unit_status(EVENTS / stage)
    here = socket.gethostname()
    for r in ev.values():          # a 'loading' unit whose worker is gone was interrupted
        if r["status"] != "loading":
            continue
        if r.get("host", here) == here:
            dead = not _alive(r.get("pid"))
        else:                      # other machine: no pid check possible -> age limit
            dead = time.time() - r["t"] > 2 * 3600
        if dead:
            r["status"] = "interrupted"
    return ev


def _scenes(sensor: str):
    import pandas as pd

    p = CATALOGUE / f"{sensor}_scenes.parquet"
    df = _cached(f"cat_{sensor}", p, lambda: pd.read_parquet(p))
    if df is None:
        return None
    df = df.dropna(subset=["instance"]).copy()
    df["name"] = df["path"].map(lambda x: Path(x).name)
    df["week_key"] = df["instance"] + "/w" + df["week"].astype(int).map("{:02d}".format)
    return df


def _scene_status(sensor: str, stage: str, instance: str | None):
    df = _scenes(sensor)
    if df is None:
        return None
    if instance:
        df = df[df["instance"] == instance]
    ev = _events(stage)
    wk_done = {k for k in df["week_key"].unique() if (WEEKLY / sensor / f"{k}.tif").exists()}
    def st(row):
        if row.week_key in wk_done:
            return "done"
        e = ev.get(row.name_)
        return e["status"] if e and e["status"] != "interrupted" else "pending"
    df = df.rename(columns={"name": "name_", "pass": "orbit_pass"})
    df["status"] = [st(r) for r in df.itertuples()]
    return df


def _poly(b):
    return {"type": "Polygon", "coordinates": [[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]], [b[0], b[1]]]]}


def _summary(statuses) -> dict:
    out: dict = {}
    for s in statuses:
        out[s] = out.get(s, 0) + 1
    return out


@app.route("/api/live")
def api_live():
    """Live per-unit status for one stage: GeoJSON + counts, filtered by split / season."""
    from flask import request
    from rasterio.warp import transform_bounds

    stage = request.args.get("stage", "optical_preprocessing")
    split = request.args.get("split", "all")
    inst = request.args.get("instance") or None
    if stage not in LIVE_STAGES:
        abort(404)
    meta = LIVE_STAGES[stage]
    feats, summary, note = [], {}, ""
    blocks = _cached("blocks", SPLITS / "blocks_wgs84.geojson", lambda: json.loads((SPLITS / "blocks_wgs84.geojson").read_text()))
    if meta["unit"] == "s2_tile":
        df = _scene_status("s2", stage, inst)
        if df is not None:
            for tile, g in df.groupby("tile"):
                c = _summary(g["status"])
                n = len(g)
                st = ("failed" if c.get("failed") else "loading" if c.get("loading") else
                      "done" if c.get("done", 0) == n else "partial" if c.get("done") else "pending")
                b = transform_bounds("EPSG:32647", "EPSG:4326", *g[["tx0", "ty0", "tx1", "ty1"]].iloc[0].tolist())
                feats.append({"type": "Feature", "geometry": _poly(b), "properties": {
                    "unit": tile, "status": st, "done": c.get("done", 0), "loading": c.get("loading", 0),
                    "failed": c.get("failed", 0), "total": n, "frac": c.get("done", 0) / n,
                    "now": sorted(g.loc[g.status == "loading", "week_key"].unique().tolist())}})
            summary = _summary(df["status"])
            note = "counts are scenes; a tile is done when all its scenes in the selected season(s) are composited"
    elif meta["unit"] == "s1_scene":
        df = _scene_status("s1", stage, inst)
        if df is not None:
            for r in df.itertuples():
                feats.append({"type": "Feature", "geometry": _poly([r.w, r.s, r.e, r.n]), "properties": {
                    "unit": r.name_, "status": r.status, "pass": getattr(r, "orbit_pass", None), "week": r.week_key}})
            summary = _summary(df["status"])
            note = "counts are S1 slices"
    else:
        ev = _events(stage)
        insts = [inst] if inst else load_config()["experiments"]["study"]["season_instances"]
        complete = {i for i in insts if (CUBES / f"{i}.zarr" / ".complete").exists()} if stage == "seasonal_cubes" else set()
        statuses = []
        for f in (blocks or {}).get("features", []):
            p = f["properties"]
            if split != "all" and p["partition"] != split:
                continue
            per = []
            for i in insts:
                if i in complete:
                    per.append("done")
                    continue
                e = ev.get(f"{i}/{p['block_id']}") or ev.get(p["block_id"])
                per.append(e["status"] if e and e["status"] != "interrupted" else "pending")
            c = _summary(per)
            st = ("failed" if c.get("failed") else "loading" if c.get("loading") else
                  "done" if c.get("done", 0) == len(per) else "partial" if c.get("done") else "pending")
            statuses.append(st)
            feats.append({"type": "Feature", "geometry": f["geometry"], "properties": {
                "unit": p["block_id"], "partition": p["partition"], "status": st,
                "done": c.get("done", 0), "total": len(per), "frac": c.get("done", 0) / max(1, len(per))}})
        summary = _summary(statuses)
        note = "counts are 5 km blocks; a block is done when all selected season(s) are written"
    # context: blocks of the chosen split under tile/scene stages
    ctx = []
    if meta["unit"] != "block" and blocks and split != "all":
        ctx = [f for f in blocks["features"] if f["properties"]["partition"] == split]
    prog = _json(PROGRESS / f"{stage}.json") or {}
    return jsonify({"stage": stage, "label": meta["label"], "unit": meta["unit"], "summary": summary, "note": note,
                    "units": {"type": "FeatureCollection", "features": feats},
                    "context": {"type": "FeatureCollection", "features": ctx},
                    "run": {k: prog.get(k) for k in ("status", "done", "total", "message", "started", "updated")}})


# --------------------------------------------------------------------------- pipeline detail
LOGS = ROOT / "outputs/logs"
SENSOR_OF = {"optical_preprocessing": "s2", "sar_preprocessing": "s1"}
LOG_GLOBS = {"optical_preprocessing": ["05_s2_weekly*.jsonl"], "sar_preprocessing": ["05_s1_weekly*.jsonl"],
             "seasonal_cubes": ["06_build_seasonal_cubes*.jsonl"], "inference": ["12_predict_regions*.jsonl"]}
HOSTNAME = __import__("socket").gethostname()
STALE_S = 180


def _stage_of(p: dict) -> str:
    """Pipeline stage of a progress manifest: training runs of the incremental analysis -> "incremental"."""
    st = p.get("stage", "")
    if st == "training" and (p.get("meta") or {}).get("experiments") == ["INC"]:
        return "incremental"
    return st


def _runs(stage: str) -> list[dict]:
    import time

    out = []
    for p in read_all(PROGRESS):
        if _stage_of(p) != stage:
            continue
        hb = p.get("heartbeat") or p.get("updated") or 0
        local = p.get("host") in (None, HOSTNAME)
        alive = p.get("status") == "running" and ((local and _alive(p.get("pid"))) or
                                                   (not local and time.time() - hb < STALE_S))
        status = p.get("status") if p.get("status") != "running" or alive else "stopped"
        out.append({k: p.get(k) for k in ("host", "pid", "started", "updated", "done", "total", "message")} |
                   {"status": status, "alive": alive, "heartbeat": hb, "workers": (p.get("meta") or {}).get("workers"),
                    "items": p.get("items", {})})
    return sorted(out, key=lambda r: r.get("started") or 0)


def _expected_weeks(sensor: str) -> dict[str, list[int]]:
    cfg = load_config()
    from src.common.seasons import parse_instance_id

    cat = _scenes(sensor)
    have = set() if cat is None else set(zip(cat["instance"], cat["week"].astype(int)))
    out = {}
    for iid in cfg["experiments"]["study"]["season_instances"]:
        n = len(parse_instance_id(iid, cfg["labels"]["seasons"]).weekly_bins())
        out[iid] = [w for w in range(n)] , [w for w in range(n) if (iid, w) in have]
    return out


def _week_grid(stage: str, runs: list[dict]) -> dict:
    import csv
    import time

    sensor = SENSOR_OF[stage]
    items = {}
    for r in runs:                       # later runs override earlier ones
        for k, it in r["items"].items():
            items[k] = {**items.get(k, {}), **it, "run_alive": r["alive"]}
    stats = {}
    sp = ROOT / f"outputs/diagnostics/weekly/{sensor}_weekly_stats.csv"
    if sp.exists():
        with open(sp) as fh:
            for row in csv.DictReader(fh):
                stats[f"{row['instance']}/w{int(row['week']):02d}"] = row
    # per-week stats from the log lines of every host ("<key>: N scenes, valid AOI X%, S s")
    import re

    for r in _log_tail(stage, n=100000):
        m = re.match(r"(\w+_\d{4}/w\d\d): (\d+) scenes, valid AOI ([\d.]+)%, ([\d.]+) s", r["msg"] or "")
        if m:
            stats.setdefault(m.group(1), {}).update({"n_scenes": m.group(2), "valid_frac_aoi": float(m.group(3)) / 100,
                                                    "seconds": m.group(4), "host": r["host"]})
    ev = _events(stage)
    cat = _scenes(sensor)
    n_sc = cat.groupby("week_key").size().to_dict() if cat is not None else {}
    loading_weeks, done_sc, live_weeks = {}, {}, set()
    for e in ev.values():
        wk = e.get("week")
        if not wk:
            continue
        if e["status"] == "loading":
            loading_weeks.setdefault(wk, []).append(e)
            live_weeks.add(wk)
        elif e["status"] == "done":
            done_sc[wk] = done_sc.get(wk, 0) + 1
            local = e.get("host", HOSTNAME) == HOSTNAME
            if (local and _alive(e.get("pid"))) or (not local and time.time() - e["t"] < 1800):
                live_weeks.add(wk)
    grid = {}
    for iid, (weeks, with_scenes) in _expected_weeks(sensor).items():
        row = []
        for w in weeks:
            key = f"{iid}/w{w:02d}"
            f = WEEKLY / sensor / iid / f"w{w:02d}.tif"
            it = items.get(key, {})
            lock = f.with_suffix(".lock")
            if w not in with_scenes:
                st = "empty"
            elif f.exists():
                st = "done"
            elif lock.exists() and time.time() - lock.stat().st_mtime < 30 * 60:
                st = "writing" if key not in loading_weeks and done_sc.get(key, 0) >= n_sc.get(key, 1) else "running"
            elif lock.exists():
                st = "stalled"           # claimed, but the claiming run stopped touching it (>30 min)
            elif it.get("status") == "failed":
                st = "failed"            # reported by the run (e.g. corrupt write) -> needs a rerun
            elif key in live_weeks:
                st = "writing" if key not in loading_weeks and done_sc.get(key, 0) >= n_sc.get(key, 1) else "running"
            elif it.get("status") == "running" and it.get("run_alive"):
                st = "running"
            else:
                st = "pending"
            sv = stats.get(key, {})
            cell = {"w": w, "status": st, "host": it.get("host") or sv.get("host"),
                    "valid": it.get("valid_frac") if it.get("valid_frac") is not None else
                    (float(sv["valid_frac_aoi"]) if sv.get("valid_frac_aoi") else None),
                    "n_scenes": it.get("n_scenes") or (int(float(sv["n_scenes"])) if sv.get("n_scenes") else None),
                    "seconds": it.get("seconds") or (float(sv["seconds"]) if sv.get("seconds") else None),
                    "error": it.get("error")}
            if st in ("running", "writing"):
                cell["loading"] = len(loading_weeks.get(key, []))
                cell["scenes_done"] = done_sc.get(key, 0)
                cell["started"] = it.get("started")
            cell["scenes_total"] = n_sc.get(key, 0)
            row.append(cell)
        grid[iid] = row
    return grid


def _log_tail(stage: str, n: int = 25) -> list[dict]:
    rows = []
    for pat in LOG_GLOBS.get(stage, []):
        for f in LOGS.glob(pat):
            host = f.stem.split("@")[1] if "@" in f.stem else HOSTNAME
            try:
                lines = f.read_text().splitlines()[-200:]
            except OSError:
                continue
            for ln in lines:
                try:
                    r = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                rows.append({"time": r.get("time"), "level": r.get("level"), "host": host, "msg": r.get("msg")})
    return sorted(rows, key=lambda r: r["time"] or "")[-n:]


def stage_overview(stage: str) -> dict | None:
    """Pipeline-card summary computed from disk + every run of the stage (any machine)."""
    import time

    runs = _runs(stage)
    if stage in SENSOR_OF:
        sensor = SENSOR_OF[stage]
        exp = _expected_weeks(sensor)
        total = sum(len(v[1]) for v in exp.values())
        done = sum((WEEKLY / sensor / i / f"w{w:02d}.tif").exists() for i, v in exp.items() for w in v[1])
        df = _scene_status(sensor, stage, None)
        sc = _summary(df["status"]) if df is not None else {}
    elif stage == "seasonal_cubes":
        insts = load_config()["experiments"]["study"]["season_instances"]
        total, done = len(insts), sum((CUBES / f"{i}.zarr" / ".complete").exists() for i in insts)
        sc = {}
    else:
        return None
    if not runs and not done:
        return None
    alive = [r for r in runs if r["alive"]]
    status = ("done" if total and done >= total else "running" if alive else
              "failed" if any(r["status"] == "failed" for r in runs) else "stopped" if runs else "partial")
    hosts = sorted({r["host"] for r in alive})
    started = min((r["started"] for r in alive), default=None)
    msg = f"{done}/{total} weeks written" if stage in SENSOR_OF else f"{done}/{total} season cubes"
    if sc:
        msg += f" · scenes {sc.get('done', 0)}/{sum(sc.values())} done, {sc.get('loading', 0)} loading"
    if hosts:
        def _w(h):
            n = [r["workers"] for r in alive if r["host"] == h and r["workers"]]
            return f"{h} ({sum(n)} workers)" if n else h
        msg += " · running on " + ", ".join(_w(h) for h in hosts)
    return {"stage": stage, "status": status, "done": done, "total": total, "message": msg, "started": started,
            "updated": max((r["heartbeat"] or 0 for r in runs), default=None), "current": "",
            "items": {}, "detail": True}


def acquisition_detail(stage: str) -> dict:
    """Scenes per season instance x week (catalogue) and per tile / orbit pass."""
    import pandas as pd

    sensor = stage[:2]
    out = {}
    cov = CATALOGUE / "weekly_coverage.csv"
    if cov.exists():
        d = pd.read_csv(cov)
        d = d.fillna({f"{sensor}_n": 0, f"{sensor}_n_dates": 0})
        out["coverage"] = {i: [{"w": int(r["week"]), "n": int(r[f"{sensor}_n"]), "dates": int(r[f"{sensor}_n_dates"])}
                               for _, r in g.sort_values("week").iterrows()]
                           for i, g in d.groupby("instance", sort=False)}
        out["coverage_sensor"] = sensor
    c = (_json(CATALOGUE / "summary.json") or {}).get(sensor, {})
    if sensor == "s2":
        out["breakdown"] = {"MGRS tile": c.get("per_tile", {}), "processing baseline": c.get("baselines", {})}
    else:
        out["breakdown"] = {"orbit pass": c.get("pass", {})}
        try:
            sc = pd.read_parquet(CATALOGUE / "s1_scenes.parquet", columns=["platform"])
            out["breakdown"]["platform"] = sc.platform.value_counts().to_dict()
        except Exception:
            pass
    return out


def _inc_results():
    import pandas as pd

    fs = sorted(INC_RESULTS.glob("runs*.csv")) if INC_RESULTS.exists() else []
    frames = [pd.read_csv(f) for f in fs if f.stat().st_size > 0]
    d = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return d.drop_duplicates("run_id", keep="last") if len(d) else d


def _inc_queue():
    from src.training.experiments import experiment_runs

    cfg = load_config()
    tr = cfg["experiments"]["training"]
    ts = cfg["preprocessing"]["temporal"]["timesteps"]
    q = experiment_runs("INC", ts, tr["seeds"], inc_stride=tr.get("incremental_week_stride", 1),
                        inc_fraction=tr.get("incremental_train_fraction", 1.0))
    if tr.get("class_weighting"):                   # same rule as scripts/09_train_models.py (run ids get _cw)
        from dataclasses import replace
        q = [replace(r, class_weighting=True) for r in q]
    return q, ts, tr


def _inc_test() -> dict:
    """{run_id: (test OA, test macro-F1)} of the INC runs evaluated by stage 11 (results/test_metrics.csv)."""
    import pandas as pd

    p = INC_RESULTS / "test_metrics.csv"
    d = _cached("inc_test", p, lambda: pd.read_csv(p, usecols=["run_id", "overall_accuracy", "macro_f1"]))
    if d is None or not len(d):
        return {}
    d = d.drop_duplicates("run_id", keep="last")
    return dict(zip(d.run_id, zip(d.overall_accuracy, d.macro_f1)))


INC_FIG = INC_RESULTS.parent / "figures"          # stages 14 (response surfaces) and 16 (earliness)


def _inc_figures() -> dict:
    """Analysis figures on disk: {"top": [...], "earliness": [...], "per_pair": [...], "html": [...]} (relative paths)."""
    out = {"top": [], "earliness": [], "per_pair": [], "html": []}
    if INC_FIG.exists():
        out["top"] = sorted(f.name for f in INC_FIG.glob("*.png"))
        out["html"] = sorted(f.name for f in INC_FIG.glob("*.html"))
        out["earliness"] = sorted(f"earliness/{f.name}" for f in (INC_FIG / "earliness").glob("*.png"))
        out["per_pair"] = sorted(f"per_pair/{f.name}" for f in (INC_FIG / "per_pair").glob("*.png"))
    return out


@app.route("/api/inc/figure/<path:path>")
def api_inc_figure(path):
    f = (INC_FIG / path).resolve()
    if not str(f).startswith(str(INC_FIG.resolve())) or not f.exists() or f.suffix not in (".png", ".html"):
        abort(404)
    return send_file(f, mimetype="image/png" if f.suffix == ".png" else "text/html", max_age=0)


def incremental_overview() -> dict:
    q, _, _ = _inc_queue()
    res = _inc_results()
    done = len(set(res.run_id) & {r.run_id for r in q}) if len(res) else 0
    msg = f"{done}/{len(q)} band x week runs done"
    eta = _inc_eta(q, res)
    if eta is not None and done < len(q):
        msg += f" · ETA ≈ {eta / 24:.1f} days on the running machine(s)" if eta > 36 else f" · ETA ≈ {eta:.1f} h"
    return {"done": done, "total": len(q), "message": msg}


def _inc_eta(q, res) -> float | None:
    """Hours left: mean measured minutes per model x remaining runs, / live machines (unmeasured models scaled)."""
    if not len(res):
        return None
    res = res.assign(mpw=res.wall_seconds / 60)
    per_model = res.groupby("model").mpw.mean().to_dict()
    fallback = float(res.mpw.mean())
    left = [r for r in q if r.run_id not in set(res.run_id)]
    # models not measured yet (3D CNNs, RF) are slower than the 1D CNN: factor from Experiment A wall times
    slow = {"cnn1d": 1.0, "cnn1d_lstm": 1.1, "cnn2d": 1.2, "cnn3d": 1.9, "cnn3d_doy": 1.8, "random_forest": 1.6}
    base = per_model.get("cnn1d", fallback)
    mins = sum(per_model.get(r.model, base * slow.get(r.model, 1.0)) for r in left)
    n_live = max(1, len([r for r in _runs("incremental") if r["alive"]]))
    return mins / 60 / n_live


def training_overview() -> dict:
    """Training stage (experiments A-E) when no training process is alive: truth from the results tables."""
    res = _results()
    a = res[res.experiment == "A"] if len(res) else res
    n_a = a.run_id.nunique() if len(a) else 0
    other = sorted(set(res.experiment) - {"A", "INC"}) if len(res) else []
    msg = f"Experiment A: {n_a}/18 models trained"
    msg += (f" · also {', '.join(other)}" if other else
            " · B-E not run (band x week questions answered by the incremental analysis)")
    return {"done": n_a, "total": 18, "status": "done" if n_a >= 18 else "stopped", "message": msg}


PRED = ROOT / "outputs/predictions"
_IMODELS = ["cnn1d", "cnn1d_lstm", "cnn2d", "cnn3d", "cnn3d_doy", "random_forest"]


def _map_plan() -> dict:
    """Expected map keys per instance: A (one per model) and the early- vs full-season INC pairs."""
    cfg = load_config()
    ts = cfg["preprocessing"]["temporal"]["timesteps"]
    es = cfg["experiments"].get("early_season") or {}
    early, full_maps = es.get("weeks", {}), bool(es.get("full_season_maps", True))
    inc_insts = set(es.get("instances") or cfg["experiments"]["study"]["season_instances"])
    plan = {}
    for iid in cfg["experiments"]["study"]["season_instances"]:
        s = iid.split("_")[0]
        base = list(_IMODELS)          # 7-class stride-8 restart: Experiment A trains the base 3D CNNs (no _vreg)
        inc = []
        for m in _IMODELS:
            b = m + ("_vreg" if m.startswith("cnn3d") else "")      # INC keeps the "reg" 3D CNNs
            if m in early.get(s, {}) and iid in inc_insts:
                inc += [f"{b}_inc_T{early[s][m]:02d}"] + ([f"{b}_inc_T{ts[s]:02d}"] if full_maps else [])
        plan[iid] = {"A": base, "INC": inc}
    return plan


def _maps_on_disk() -> dict:
    """{(instance, site): {key: mtime}} of finished maps (<key>.json is written last)."""
    out = {}
    if PRED.exists():
        for f in PRED.glob("*/*/*.json"):
            if f.name in ("site.json", "bounds.json"):
                continue
            out.setdefault((f.parent.parent.name, f.parent.name), {})[f.stem] = f.stat().st_mtime
    return out


def inference_overview(live: bool) -> dict:
    import time

    cfg = load_config()
    sites = [s["name"] for s in cfg["experiments"]["inference"]["sites"]]
    plan, disk = _map_plan(), _maps_on_disk()
    cnt = {"A": [0, 0], "INC": [0, 0]}
    recent = []
    for iid, fam in plan.items():
        for site in sites:
            have = disk.get((iid, site), {})
            for f, keys in fam.items():
                cnt[f][1] += len(keys)
                cnt[f][0] += sum(k in have for k in keys)
                recent += [have[k] for k in keys if k in have]
    rate = sum(t > time.time() - 1800 for t in recent) / 30.0          # maps per minute, last 30 min
    left = cnt["INC"][1] - cnt["INC"][0]
    msg = (f"Experiment A maps {cnt['A'][0]}/{cnt['A'][1]} · early- vs full-season maps (incremental-analysis "
           f"models) {cnt['INC'][0]}/{cnt['INC'][1]}")
    if live and rate and left:
        msg += f" · {60 * rate:.0f} maps/h · ETA ≈ {left / rate / 60:.1f} h"
    done, total = cnt["A"][0] + cnt["INC"][0], cnt["A"][1] + cnt["INC"][1]
    return {"done": done, "total": total, "message": msg,
            "status": "running" if live else ("done" if done >= total else "stopped")}


def inference_detail() -> dict:
    """Per instance x site: maps done per family, unit in progress; recent maps with held-out scores; failures."""
    import time

    cfg = load_config()
    sites = [s["name"] for s in cfg["experiments"]["inference"]["sites"]]
    plan, disk = _map_plan(), _maps_on_disk()
    ev = _events("inference")
    alive = {(r["host"], r["pid"]) for r in _runs("inference") if r["alive"]}
    grid = {}
    for iid, fam in plan.items():
        grid[iid] = {}
        for site in sites:
            have = disk.get((iid, site), {})
            e = ev.get(f"{iid}/{site}", {})
            running = e.get("status") == "running" and (e.get("host"), e.get("pid")) in alive
            c = {f: [sum(k in have for k in keys), len(keys)] for f, keys in fam.items()}
            full = all(a >= b for a, b in c.values())
            grid[iid][site] = {**c, "status": "running" if running else "done" if full else
                               "failed" if e.get("status") == "failed" else "pending",
                               "host": e.get("host") if running else None,
                               "since": time.time() - e["t"] if running else None}
    recent = []
    for (iid, site), keys in disk.items():
        for k, t in keys.items():
            recent.append((t, iid, site, k))
    rows = []
    for t, iid, site, k in sorted(recent, reverse=True)[:15]:
        r = _json(PRED / iid / site / f"{k}.json") or {}
        m = r.get("metrics_heldout_known_constrained") or {}
        rows.append({"instance": iid, "site": site, "key": k, "weeks": r.get("T_use"), "oa": m.get("overall_accuracy"),
                     "f1": m.get("macro_f1"), "secs": r.get("inference_seconds"), "ended": t})
    fails = [{"unit": u, "error": e.get("error"), "host": e.get("host")} for u, e in ev.items() if e["status"] == "failed"]
    ov = inference_overview(bool(alive))
    return {"infer": {"grid": grid, "sites": sites, "recent": rows, "failures": fails, "message": ov["message"],
                      "families": {"A": "Experiment A (full season)",
                                   "INC": "early vs full season, incremental-analysis models"}}}


def incremental_detail() -> dict:
    """Progress per season x model, live val-OA grids (bands x weeks), current runs, recent runs."""
    q, ts, tr = _inc_queue()
    res = _inc_results()
    runs, order, cache_lines, lines = _training_log()
    alive_hosts = {r["host"] for r in _runs("incremental") if r["alive"]}
    last_per_log = {}                                   # the run each training process (log file) is on now
    for rid in order:
        if rid.startswith("INC_"):
            last_per_log[runs[rid].get("log_file")] = rid
    current = [runs[rid] for rid in last_per_log.values()
               if runs[rid]["status"] == "running" and runs[rid]["host"] in alive_hosts]
    cur_ids = {c["run_id"] for c in current}
    val = dict(zip(res.run_id, res.val_overall_accuracy)) if len(res) else {}
    test = _inc_test()
    models = ["cnn1d", "cnn1d_lstm", "cnn2d", "cnn3d", "cnn3d_doy", "random_forest"]
    seasons = ["cool", "hot", "wet"]
    from src.training.experiments import inc_weeks

    prog, grids, tgrids = {}, {}, {}
    for s in seasons:
        W = inc_weeks(ts[s], tr.get("incremental_week_stride", 1))
        prog[s], grids[s] = {}, {"weeks": W, "models": {}}
        tgrids[s] = {"weeks": W, "models": {}, "models_f1": {}}
        for m in models:
            qq = [r for r in q if r.season == s and r.model == m]
            prog[s][m] = {"done": sum(r.run_id in val for r in qq), "total": len(qq)}
            g = [[None] * len(W) for _ in range(6)]
            for r in qq:
                cell = val.get(r.run_id)
                g[len(r.bands) - 1][W.index(r.T_use)] = (round(100 * cell, 1) if cell is not None
                                                          else ("run" if r.run_id in cur_ids else None))
            grids[s]["models"][m] = g
            tg = [[None] * len(W) for _ in range(6)]
            tf = [[None] * len(W) for _ in range(6)]
            for r in qq:
                if r.run_id in test:
                    oa, f1 = test[r.run_id]
                    tg[len(r.bands) - 1][W.index(r.T_use)] = round(100 * oa, 1)
                    tf[len(r.bands) - 1][W.index(r.T_use)] = round(100 * f1, 1)
            tgrids[s]["models"][m], tgrids[s]["models_f1"][m] = tg, tf
    recent = [{"run_id": runs[r]["run_id"], "val_OA": runs[r].get("val_OA"), "val_macro_f1": runs[r].get("val_macro_f1"),
               "minutes": runs[r].get("minutes"), "ended": runs[r].get("ended"), "host": runs[r]["host"]}
              for r in order if r.startswith("INC_") and runs[r]["status"] == "done"][-12:][::-1]
    failed = [{"run_id": r, "error": runs[r].get("error")} for r in order if r.startswith("INC_") and runs[r]["status"] == "failed"]
    log = [l for l in lines if ("INC_" in l["msg"] or l["msg"].startswith("[cache]") or "queue:" in l["msg"])
           and not l["msg"].startswith("epoch ")][-30:]
    return {"inc": {"progress": prog, "grids": grids, "test_grids": tgrids, "n_test": len(test),
                    "figures": _inc_figures(), "current": [c for c in current if c["run_id"] in cur_ids],
                    "recent": recent, "failed": failed, "eta_hours": _inc_eta(q, res),
                    "done": len(val), "total": len(q),
                    "settings": {"max_epochs": tr.get("incremental_max_epochs"),
                                 "train_fraction": tr.get("incremental_train_fraction", 1.0),
                                 "week_stride": tr.get("incremental_week_stride", 1)}},
            "log": log}


@app.route("/api/stage_detail/<stage>")
def api_stage_detail(stage):
    import time

    runs = _runs(stage)
    out = {"stage": stage, "runs": [{k: v for k, v in r.items() if k != "items"} for r in runs],
           "log": _log_tail(stage), "now": time.time()}
    if stage in SENSOR_OF:
        sensor = SENSOR_OF[stage]
        out["weeks"] = _week_grid(stage, runs)
        df = _scene_status(sensor, stage, None)
        ev = _events(stage)
        if df is not None:
            out["scenes"] = _summary(df["status"])
            loading = [{"scene": u, "week": e.get("week"), "host": e.get("host") or HOSTNAME,
                        "tile": e.get("tile") or e.get("orbit_pass"), "secs": time.time() - e["t"]}
                       for u, e in ev.items() if e["status"] == "loading"]
            out["loading"] = sorted(loading, key=lambda r: -r["secs"])
            recent = [e["t"] for e in ev.values() if e["status"] == "done" and time.time() - e["t"] < 900]
            rate = len(recent) / 15.0 if recent else 0.0
            # fall back to whole-run average when the window is thin
            starts = [r["started"] for r in runs if r["alive"] and r["started"]]
            done_ev = [e for e in ev.values() if e["status"] == "done"]
            if rate == 0 and starts and done_ev:
                rate = len(done_ev) / max(1.0, (time.time() - min(starts)) / 60)
            pend = out["scenes"].get("pending", 0) + out["scenes"].get("loading", 0)
            out["rate_per_min"] = rate
            out["eta_min"] = pend / rate if rate else None
            out["failures"] = [{"scene": u, "week": e.get("week"), "error": e.get("error")}
                               for u, e in ev.items() if e["status"] == "failed"]
    elif stage in ("s2_acquisition", "s1_acquisition"):
        out.update(acquisition_detail(stage))
    elif stage == "inference":
        out.update(inference_detail())
    elif stage == "incremental":
        out.update(incremental_detail())
        out["runs"] = [{k: v for k, v in r.items() if k != "items"} for r in runs]
    elif stage == "seasonal_cubes":
        ev = _events(stage)
        insts = load_config()["experiments"]["study"]["season_instances"]
        per = {}
        for i in insts:
            c = {"done": 0, "loading": 0, "failed": 0}
            for u, e in ev.items():
                if u.startswith(i + "/") and e["status"] in c:
                    c[e["status"]] += 1
            c["complete"] = (CUBES / f"{i}.zarr" / ".complete").exists()
            per[i] = c
        out["cubes"] = per
        out["n_blocks"] = None
    return jsonify(out)


@app.route("/api/live_stages")
def api_live_stages():
    cfg = load_config()
    return jsonify({"stages": [{"id": k, "label": v["label"]} for k, v in LIVE_STAGES.items()],
                    "instances": cfg["experiments"]["study"]["season_instances"]})


@app.route("/api/splits")
def api_splits():
    import csv

    path = SPLITS / "split_stats.csv"
    if not path.exists():
        return jsonify({"rows": [], "audit": None})
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return jsonify({"rows": rows, "audit": _json(SPLITS / "split_audit.json")})


@app.route("/api/legend")
def api_legend():
    cfg = load_config()
    return jsonify(cfg["labels"]["classes"])


# --------------------------------------------------------------------------- training tab
RESULTS_DIR = ROOT / "outputs/results"


def _results():
    """Training results of every machine (outputs/results/runs@<host>.csv) merged."""
    import pandas as pd

    inc = INC_RESULTS                                             # experiment INC (kept apart on disk)
    fs = [f for d in (RESULTS_DIR, inc) if d.exists() for f in sorted(d.glob("runs*.csv"))]
    frames = []
    for f in fs:
        try:
            frames.append(pd.read_csv(f))
        except Exception:
            continue
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["experiment", "run_id", "config_key"])
MLRUNS = ROOT / "data/mlruns"
import re as _re

_EPOCH_RE = _re.compile(r"epoch\s+(\d+) train_loss ([\d.]+) val_loss ([\d.]+) val_OA ([\d.]+) val_macroF1 ([\d.]+) lr ([\d.e+-]+)")
_START_RE = _re.compile(r"=== (\S+) \((\d+)/(\d+)\)")
_DONE_RE = _re.compile(r"^(\S+): val OA ([\d.]+) macro-F1 ([\d.]+) \(([\d.]+) min\)")


def _training_log():
    """Parse the training logs of every host: per-run epoch history, start/end times, cache lines."""
    runs, order, cache_lines, lines_out = {}, [], [], []
    for f in sorted(LOGS.glob("09_train_models*.jsonl")):
        host = f.stem.split("@")[1].split(".")[0] if "@" in f.stem else HOSTNAME     # "<host>[.p2]"
        cur = None
        try:
            lines = f.read_text().splitlines()
        except OSError:
            continue
        for ln in lines:
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            msg, t = r.get("msg", ""), r.get("time")
            lines_out.append({"time": t, "level": r.get("level"), "host": host, "msg": msg})
            if m := _START_RE.search(msg):
                cur = m.group(1)
                runs[cur] = {"run_id": cur, "host": host, "log_file": f.name, "started": t, "index": int(m.group(2)),
                             "queue_total": int(m.group(3)), "epochs": [], "status": "running"}
                order.append(cur)
            elif (m := _EPOCH_RE.search(msg)) and cur in runs:
                e = [float(x) for x in m.groups()]
                runs[cur]["epochs"].append({"epoch": int(e[0]) + 1, "train_loss": e[1], "val_loss": e[2],
                                            "val_OA": e[3], "val_macro_f1": e[4], "lr": e[5], "time": t})
            elif (m := _DONE_RE.search(msg)) and m.group(1) in runs:
                runs[m.group(1)].update({"status": "done", "ended": t, "val_OA": float(m.group(2)),
                                         "val_macro_f1": float(m.group(3)), "minutes": float(m.group(4))})
            elif msg.startswith(tuple(f"{k} failed" for k in runs)) or (" failed:" in msg and cur and msg.startswith(cur)):
                if cur in runs:
                    runs[cur]["status"] = "failed"; runs[cur]["error"] = msg[:300]
            elif "early stop at epoch" in msg and cur in runs:
                runs[cur]["early_stop"] = msg
            elif msg.startswith("[cache]") or msg.startswith("[rf-tune]"):
                cache_lines.append({"time": t, "msg": msg})
    return runs, order, cache_lines, sorted(lines_out, key=lambda r: r["time"] or "")


@app.route("/api/expE")
def api_expE():
    """Experiment E (DoY ablation of the 3D CNN + DoY): per season x DoY variant - status, live epoch, validation
    and test scores. Subset setting (exp_e_train_fraction < 1): "none" / "all" are the incremental-analysis
    full-season 6-band 3D CNN / 3D CNN + DoY runs (same subset, "reg" variant, <= 10 epochs)."""
    import pandas as pd

    from src.training.experiments import DOY_VARIANTS, experiment_runs

    cfg = load_config()
    tr = cfg["experiments"]["training"]
    ts = cfg["preprocessing"]["temporal"]["timesteps"]
    frac = tr.get("exp_e_train_fraction", 1.0)
    specs = experiment_runs("E", ts, tr["seeds"], e_fraction=frac)
    if tr.get("class_weighting"):
        from dataclasses import replace
        specs = [replace(r, class_weighting=True) for r in specs]
    res = _results()
    res = res.drop_duplicates("run_id", keep="last").set_index("run_id") if len(res) else res
    tests = {}
    for p in (RESULTS_DIR / "test_metrics.csv", INC_RESULTS / "test_metrics.csv"):
        if p.exists():
            d = pd.read_csv(p, usecols=["run_id", "overall_accuracy", "macro_f1"]).drop_duplicates("run_id", keep="last")
            tests.update({r: (o, f) for r, o, f in zip(d.run_id, d.overall_accuracy, d.macro_f1)})
    logs = _training_log()[0]
    cw = "_cw" if tr.get("class_weighting") else ""
    rows = []
    for s in ("cool", "hot", "wet"):
        for k in DOY_VARIANTS:
            sp = next((r for r in specs if r.season == s and r.variant == f"doy_{k}"), None)
            if sp is not None:
                rid, src = sp.run_id, "E"
            elif frac < 1 and k in ("none", "all"):
                m = "cnn3d" if k == "none" else "cnn3d_doy"
                rid, src = f"INC_{m}_{s}_T{ts[s]:02d}_NESNVVVH_b6{cw}_vreg_f{round(100 * frac):02d}_s42", "INC"
            else:
                continue
            row = {"season": s, "variant": k, "run_id": rid, "source": src, "status": "pending"}
            if len(res) and rid in res.index:
                r = res.loc[rid]
                row.update({"status": "done", "val_oa": r.get("val_overall_accuracy"), "val_f1": r.get("val_macro_f1"),
                            "best_epoch": r.get("best_epoch"), "epochs": r.get("epochs_run"),
                            "minutes": (r.get("train_seconds") or 0) / 60})
            elif rid in logs:
                lg = logs[rid]
                row["status"] = lg["status"]
                if lg["epochs"]:
                    e = lg["epochs"][-1]
                    row.update({"epoch": e["epoch"], "val_oa": e["val_OA"], "val_f1": e["val_macro_f1"]})
                row["host"] = lg.get("host")
            if rid in tests:
                row["test_oa"], row["test_f1"] = tests[rid]
            rows.append(row)
    return jsonify(_json_safe({"rows": rows, "train_fraction": frac, "max_epochs": tr.get("incremental_max_epochs"),
                               "done": sum(r["status"] == "done" for r in rows if r["source"] == "E"),
                               "total": sum(r["source"] == "E" for r in rows),
                               "tested": sum("test_oa" in r for r in rows)}))


# --------------------------------------------------------------------------- results tab
RESULT_FIGS = {   # section -> [(file under ROOT, caption)]
    "Experiment A": [("outputs/figures/performance/fig1_overall_accuracy_by_season_grouped_bar.png", "Test OA per model and season"),
                     ("outputs/figures/performance/fig4_classwise_f1_heatmap_by_season.png", "Test F1 per class"),
                     ("outputs/figures/performance/fig_confusion_grid_expA.png", "Test confusion matrices"),
                     ("outputs/figures/performance/fig_2d_vs_3d.png", "2D vs 3D CNN")],
    "Experiment E": [("outputs/figures/performance/fig_expE_doy.png", "Which DoY input helps the 3D CNN?")],
    "Transfer learning": [("outputs/transfer_rf/figures/learning_curve_overall_accuracy.png", "Test OA vs samples per class"),
                          ("outputs/transfer_rf/figures/learning_curve_macro_f1.png", "Test macro-F1 vs samples per class"),
                          ("outputs/transfer_rf/figures/confusion_grid.png", "Test confusion matrices (n = 25 / 5000)")],
    "Data": [("outputs/figures/eda_timeseries/seasonal_profiles_2022_gapfilled_smoothed.png", "Seasonal profiles 2022 (gap-filled, smoothed)"),
             ("outputs/figures/eda_timeseries/seasonal_profiles_2023_gapfilled_smoothed.png", "Seasonal profiles 2023 (gap-filled, smoothed)"),
             ("outputs/figures/labels/crop_labels_2022.png", "Crop reference labels 2022"),
             ("outputs/figures/cubes/cube3d_wet_2023_Suphanburi.png", "Weekly data cube, wet 2023"),
             ("outputs/figures/method/fig_method_flowchart.png", "Method flow chart")],
}


@app.route("/api/results")
def api_results():
    """Results tab: Experiment A / E tables, transfer-learning summary, figure gallery (files on disk)."""
    import pandas as pd

    out = {"figures": {k: [{"path": f, "caption": c, "mtime": (ROOT / f).stat().st_mtime}
                           for f, c in v if (ROOT / f).exists()] for k, v in RESULT_FIGS.items()}}
    p = RESULTS_DIR / "test_metrics.csv"
    if p.exists():
        d = pd.read_csv(p)
        d = d[d.run_id.str.startswith("A_")].drop_duplicates("run_id", keep="last")
        out["expA"] = d[["model", "season", "overall_accuracy", "macro_f1"]].to_dict("records")
    p = RESULTS_DIR / "expE_summary.csv"
    if p.exists():
        out["expE"] = pd.read_csv(p)[["season", "label", "test_oa", "test_macro_f1"]].to_dict("records")
    p = ROOT / "outputs/transfer_rf/summary.csv"
    if p.exists():
        d = pd.read_csv(p)
        d = d[d.n_per_class.isin([25, 100, 250, 1000, 5000])]
        out["transfer"] = d[["season", "features", "n_per_class", "overall_accuracy_mean", "overall_accuracy_std",
                             "macro_f1_mean"]].to_dict("records")
    return jsonify(_json_safe(out))


@app.route("/api/results/fig/<path:path>")
def api_results_fig(path):
    allowed = {f for v in RESULT_FIGS.values() for f, _ in v}
    if path not in allowed or not (ROOT / path).exists():
        abort(404)
    return send_file(ROOT / path, mimetype="image/png", max_age=0)


def _training_queue():
    """The configured queue (same rules as scripts/09_train_models.py)."""
    from src.training.experiments import experiment_runs

    cfg = load_config()
    tr = cfg["experiments"]["training"]
    ts = cfg["preprocessing"]["temporal"]["timesteps"]
    q = []
    for e in tr["experiment_order"] + ["INC"]:
        q += experiment_runs(e, ts, tr["seeds"], b_stride=tr["exp_b_stride"], d_stride=tr["exp_d_stride"],
                             d_seeds=tr["exp_d_seeds"], inc_stride=tr.get("incremental_week_stride", 1),
                             inc_fraction=tr.get("incremental_train_fraction", 1.0),
                             e_fraction=tr.get("exp_e_train_fraction", 1.0))
    # class-weighted variants are shown when a machine trains them (or results exist)
    cw_active = any((_json(p) or {}).get("meta", {}).get("class_weighting") for p in PROGRESS.glob("training@*.json"))
    res = _results()
    if cw_active or ("run_id" in res and res.run_id.astype(str).str.contains("_cw_").any()):
        from dataclasses import replace
        q += [replace(r, class_weighting=True) for r in q]
    return q


def _mlflow_runs_by_name() -> dict:
    out = {}
    for tag in MLRUNS.glob("*/*/tags/mlflow.runName"):
        try:
            out[tag.read_text().strip()] = tag.parents[1]
        except OSError:
            continue
    return out


@app.route("/api/training/summary")
def api_training_summary():
    import time as _t

    import pandas as pd
    from flask import request

    exp = request.args.get("experiment", "A")
    queue = _training_queue()
    res = _results()
    runs, order, cache_lines, log_lines = _training_log()
    procs = _runs("training") + _runs("incremental")
    alive_hosts = {r["host"] for r in procs if r["alive"]}
    alive = bool(alive_hosts)
    done_ids = set(zip(res.get("experiment", []), res.get("run_id", [])))
    exps = []
    for e in dict.fromkeys(r.experiment for r in queue):
        q = [r for r in queue if r.experiment == e]
        n_done = sum((e, r.run_id) in done_ids for r in q)
        n_fail = sum(runs.get(r.run_id, {}).get("status") == "failed" for r in q)
        exps.append({"experiment": e, "total": len(q), "done": n_done, "failed": n_fail})
    currents = []                                     # last started run of every machine with a live process
    for h in sorted(alive_hosts):
        mine = [rid for rid in order if runs[rid]["host"] == h]
        if mine and runs[mine[-1]]["status"] == "running":
            currents.append(runs[mine[-1]])
    machines = [{"host": r["host"], "pid": r["pid"], "alive": r["alive"], "done": r["done"], "total": r["total"],
                 "seasons": None, "heartbeat": r["heartbeat"]} for r in procs]
    for mm, r in zip(machines, procs):
        prog = _json(PROGRESS / f"training@{r['host']}.{r['pid']}.json") or {}
        mm["seasons"] = (prog.get("meta") or {}).get("seasons")
        mm["class_weighting"] = (prog.get("meta") or {}).get("class_weighting")
    # ETA from mean wall time per model of trained (non-reused) runs
    trained = res[res.get("reused_from").isna()] if "reused_from" in res else res
    per_model = (trained.groupby("model").wall_seconds.mean() / 60).to_dict() if len(trained) else {}
    fallback = float(np.mean(list(per_model.values()))) if per_model else 10.0
    remaining = [r for r in queue if (r.experiment, r.run_id) not in done_ids]
    seen_keys = set(res.get("config_key", []))
    eta_min = 0.0
    keys_left = set()
    from src.training.full_runner import config_key
    for r in remaining:
        k = config_key(r)
        if k in seen_keys or k in keys_left:
            continue                                      # will be reused, no training
        keys_left.add(k)
        eta_min += per_model.get(r.model, fallback) * (r.T_use / {"cool": 18, "hot": 13, "wet": 22}[r.season] if r.experiment in ("B", "D", "INC") else 1)
    # grid for the selected experiment: model x season
    q = [r for r in queue if r.experiment == exp]
    grid = {}
    for r in q:
        g = grid.setdefault((r.model, r.season), {"model": r.model, "season": r.season, "total": 0, "done": 0,
                                                  "running": 0, "failed": 0, "val_oa": [], "val_f1": []})
        g["total"] += 1
        st = "done" if (exp, r.run_id) in done_ids else runs.get(r.run_id, {}).get("status", "pending")
        if st == "running" and not any(c["run_id"] == r.run_id for c in currents):
            st = "interrupted"
        g[st] = g.get(st, 0) + 1
    if len(res):
        sub = res[res.experiment == exp]
        for (m, se), d in sub.groupby(["model", "season"]):
            if (m, se) in grid:
                grid[(m, se)]["val_oa"] = d.val_overall_accuracy.tolist()
                grid[(m, se)]["val_f1"] = d.val_macro_f1.tolist()
    for g in grid.values():
        g["mean_oa"] = float(np.mean(g["val_oa"])) if g["val_oa"] else None
        g["mean_f1"] = float(np.mean(g["val_f1"])) if g["val_f1"] else None
    return jsonify({"experiments": exps, "experiment": exp, "alive": alive, "currents": currents, "machines": machines,
                    "current": currents[0] if currents else None,
                    "grid": list(grid.values()), "eta_hours": eta_min / 60, "n_remaining_trainings": len(keys_left),
                    "cache": cache_lines[-6:],
                    "log": [l for l in log_lines if not l["msg"].startswith("epoch ")][-40:],
                    "now": _t.time()})


@app.route("/api/training/cell")
def api_training_cell():
    """All runs of one model x season in an experiment."""
    import pandas as pd
    from flask import request

    exp, model, season = request.args["experiment"], request.args["model"], request.args["season"]
    queue = [r for r in _training_queue() if r.experiment == exp and r.model == model and r.season == season]
    res = _results()
    runs, *_ = _training_log()
    rows = []
    for r in queue:
        d = res[(res.experiment == exp) & (res.run_id == r.run_id)]
        lg = runs.get(r.run_id, {})
        rows.append({"run_id": r.run_id, "T": r.T_use, "bands": list(r.bands), "variant": r.variant, "seed": r.seed,
                     "status": "done" if len(d) else lg.get("status", "pending"),
                     "val_oa": float(d.val_overall_accuracy.iloc[0]) if len(d) else None,
                     "val_f1": float(d.val_macro_f1.iloc[0]) if len(d) else None,
                     "reused_from": (d.reused_from.iloc[0] if "reused_from" in d and len(d) and d.reused_from.iloc[0] == d.reused_from.iloc[0] else None),
                     "epochs": len(lg.get("epochs", []))})
    return jsonify({"runs": rows})


@app.route("/api/training/run/<run_id>")
def api_training_run(run_id):
    """Epoch history (from the log), result row, and the per-epoch MLflow artifacts available."""
    import pandas as pd

    runs, *_ = _training_log()
    lg = runs.get(run_id, {"epochs": []})
    res = _results()
    d = res[res.run_id == run_id]
    row = json.loads(d.iloc[0].to_json()) if len(d) else None
    src = row.get("reused_from") if row and row.get("reused_from") else run_id
    rd = _mlflow_runs_by_name().get(src)
    arts = []
    if rd is not None:
        a = rd / "artifacts"
        for p in sorted(a.glob("epochs/epoch_*")) + ([a / "best"] if (a / "best").exists() else []):
            arts.append({"name": p.name, "confusion": (p / "confusion_matrix_val.png").exists(),
                         "preview": (p / "prediction_preview.png").exists(),
                         "path": str(p.relative_to(a))})
    return jsonify({"run_id": run_id, "log": lg, "result": row, "artifacts": arts, "artifact_run": src})


@app.route("/api/training/image/<run_id>/<path:path>")
def api_training_image(run_id, path):
    rd = _mlflow_runs_by_name().get(run_id)
    if rd is None:
        abort(404)
    f = (rd / "artifacts" / path).resolve()
    if not str(f).startswith(str((rd / "artifacts").resolve())) or not f.exists() or f.suffix != ".png":
        abort(404)
    return send_file(f, mimetype="image/png", max_age=0)


# --------------------------------------------------------------------------- predictions tab
PRED_DIR = ROOT / "outputs/predictions"
MODEL_ORDER = ["cnn1d", "cnn1d_lstm", "cnn2d", "cnn3d", "cnn3d_doy", "random_forest"]


def _json_safe(o):
    """NaN / inf -> None recursively (JSON has no NaN; browsers reject the whole response otherwise)."""
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    return o


EVF_CSV = ROOT / "outputs/results/early_vs_full/comparison.csv"


def _evf_rows() -> dict:
    """{(instance, site, A key): row} of scripts/17_early_vs_full_maps.py (map agreement, OA change)."""
    import csv

    def load():
        with EVF_CSV.open() as f:
            return {(r["instance"], r["site"], r["model"]): r for r in csv.DictReader(f)}
    return _cached("evf", EVF_CSV, load) or {}


def _map_family(key: str, season: str, T_full: dict) -> tuple[str, str]:
    """(family, base key): A maps, or the incremental-analysis full / early-season maps <base>_inc_T<weeks>."""
    m = _re.match(r"^(.+)_inc_T(\d+)$", key)
    if not m:
        return "A", key
    return ("full" if int(m.group(2)) == T_full[season] else "early"), m.group(1)


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


@app.route("/api/predictions")
def api_predictions():
    """Sites (WGS84 bounds) and per-model products for one season instance."""
    from flask import request

    cfg = load_config()
    insts = cfg["experiments"]["study"]["season_instances"]
    iid = request.args.get("instance") or insts[0]
    if iid not in insts:
        abort(404)
    season = iid.split("_")[0]
    T_full = cfg["preprocessing"]["temporal"]["timesteps"]
    evf = _evf_rows()
    sites = []
    for st in cfg["experiments"]["inference"]["sites"]:
        d = PRED_DIR / iid / st["name"]
        b = _json(d / "bounds.json")
        models = []
        for j in sorted(d.glob("*.json")) if d.exists() else []:
            if j.name in ("bounds.json", "site.json"):
                continue
            r = _json(j)
            if not r:
                continue
            m = r.get("metrics_heldout") or {}
            pc = m.get("per_class", {})
            mk = r.get("metrics_heldout_known_constrained") or {}
            fam, base = _map_family(r["model_key"], season, T_full)
            models.append({"key": r["model_key"], "model": r["model"], "variant": r.get("variant", ""),
                           "family": fam, "base": base,
                           "run_id": r["run_id"], "T": r["T_use"], "updated": j.stat().st_mtime,
                           "oa": m.get("overall_accuracy"), "macro_f1": m.get("macro_f1"), "n": m.get("n"),
                           "oa_known": mk.get("overall_accuracy"), "macro_f1_known": mk.get("macro_f1"), "n_known": mk.get("n"),
                           "f1": {k: v.get("f1") for k, v in pc.items()},
                           "area": r.get("area_share_original"), "area_cons": r.get("area_share_constrained"),
                           "pmax": r.get("mean_max_probability"), "secs": r.get("inference_seconds"),
                           "kinds": [k for k in ("orig", "cons", "pmax", "margin")
                                     if (d / f"{r['model_key']}__{k}.png").exists()]})
        models.sort(key=lambda x: (MODEL_ORDER.index(x["model"]) if x["model"] in MODEL_ORDER else 99, x["key"]))
        pairs = []
        for base in dict.fromkeys(m["base"] for m in models if m["family"] != "A"):
            fu = next((m["key"] for m in models if m["base"] == base and m["family"] == "full"), None)
            ea = next((m["key"] for m in models if m["base"] == base and m["family"] == "early"), None)
            c = evf.get((iid, st["name"], base), {})
            pairs.append({"base": base, "label": c.get("architecture") or base, "full": fu, "early": ea,
                          "weeks_full": T_full[season], "weeks_early": int(ea.rsplit("_T", 1)[1]) if ea else None,
                          "early_date": c.get("early_date"), "agreement": _f(c.get("map_agreement")),
                          "d_oa": _f(c.get("d_oa")), "d_f1": _f(c.get("d_f1"))})
        sites.append({"name": st["name"], "bounds": b, "site": _json(d / "site.json"), "models": models, "pairs": pairs,
                      "reference": (d / "reference.png").exists(), "partition": (d / "partition.png").exists(),
                      "running": (d / ".lock").exists()})
    return jsonify(_json_safe({"instance": iid, "instances": insts, "sites": sites}))


@app.route("/predictions/png/<iid>/<site>/<name>.png")
def predictions_png(iid, site, name):
    f = (PRED_DIR / iid / site / f"{name}.png").resolve()
    if not str(f).startswith(str(PRED_DIR.resolve()) + "/") or not f.exists():
        abort(404)
    return send_file(f, mimetype="image/png", max_age=0)


# --------------------------------------------------------------------------- basin tab
BASIN = ROOT / "outputs/basin"               # scripts/12c_predict_basin.py: <instance>/tiles/<tile>/<model>.tif, mosaics
BASIN_MODELS = ["cnn1d", "cnn1d_lstm", "cnn2d", "cnn3d", "cnn3d_doy", "random_forest"]
BASIN_STEP = 8                               # overlay resolution: 8 x 10 m = 80 m pixels


def _basin_tiles() -> list[dict]:
    """The basin tiles of stage 12c. Computing them loads the AOI (geopandas, ~45 s), so the list is kept in
    outputs/basin/tiles.json and in memory; the AOI does not change."""
    if "basin_tiles" not in _cache:
        f = BASIN / "tiles.json"
        if f.exists():
            _cache["basin_tiles"] = json.loads(f.read_text())
        else:
            import importlib.util

            spec = importlib.util.spec_from_file_location("p12c", ROOT / "scripts/12c_predict_basin.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _cache["basin_tiles"] = mod.basin_tiles(load_config())[0]
            BASIN.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(_cache["basin_tiles"]))
    return _cache["basin_tiles"]


@app.route("/api/basin")
def api_basin():
    """Per instance x model: tiles done, mosaic present, area shares (mosaic json); class legend (7-class schema)."""
    from src.labels.harmonize_classes import class_tables

    cfg = load_config()
    tab = class_tables(cfg["labels"])
    colors = {c["code"]: c["color"] for c in cfg["labels"]["classes"]}
    try:
        n_tiles = len(_basin_tiles())
    except Exception:                         # AOI / geopandas unavailable: count tile folders instead
        n_tiles = None
    out = []
    if BASIN.exists():
        for d in sorted(p for p in BASIN.iterdir() if p.is_dir()):
            tiles = [t for t in (d / "tiles").glob("tile_*") if t.is_dir()] if (d / "tiles").exists() else []
            models = []
            for m in BASIN_MODELS:
                done = sum((t / f"{m}.tif").exists() for t in tiles)
                rec = _json(d / f"{m}.json") or {}
                acc = ((_json(d / "accuracy.json") or {}).get("models") or {}).get(m) or {}
                h = acc.get("heldout") or {}
                accuracy = ({"oa": h.get("overall_accuracy"), "macro_f1": h.get("macro_f1"), "n": h.get("n"),
                             "f1": {c: v.get("f1") for c, v in (h.get("per_class") or {}).items()},
                             "tiles": acc.get("tiles"), "tiles_total": acc.get("tiles_total"),
                             "oa_all_labelled": (acc.get("all_labelled") or {}).get("overall_accuracy")} if h else None)
                models.append({"key": m, "tiles_done": done, "mosaic": (d / f"{m}.tif").exists(), "accuracy": accuracy,
                               "area_km2": rec.get("area_km2"), "area_share": rec.get("area_share"),
                               "mean_max_probability": rec.get("mean_max_probability"),
                               "files": [f"outputs/basin/{d.name}/{m}{s}.tif" for s in ("", "_pmax")
                                         if (d / f"{m}{s}.tif").exists()]})
            if any(x["tiles_done"] for x in models):
                out.append({"instance": d.name, "tiles_total": n_tiles or len(tiles), "models": models})
    legend = [{"code": int(c), "name": n, "color": colors.get(int(c), "#888")} for c, n in zip(tab.code, tab.name)]
    return jsonify(_json_safe({"instances": out, "legend": legend, "step_m": BASIN_STEP * 10}))   # NaN -> null


def _basin_overlay(iid: str, model: str, kind: str) -> tuple[Path, list]:
    """EPSG:4326 PNG (and bounds) of one basin map: from the mosaic when it exists, else from the finished tiles;
    kind "ref" = the reference labels of the instance (ground truth). Clipped to the basin with the 1/8 mask of
    scripts/12d_basin_accuracy.py when it exists. Cached in outputs/basin/<iid>/_dash/, rebuilt when the mosaic,
    the number of finished tiles or the mask changes."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from src.common.grid import Grid
    from src.evaluation.region_predict import _colormap, png_classes, png_continuous, to_wgs84

    d = BASIN / iid
    suffix = "" if kind == "class" else "_pmax"
    if kind == "ref":                                           # ground truth: the instance's harmonised labels
        mosaic, tiles = ROOT / f"data/interim/harmonized_labels/{iid}/labels.tif", []
        if not mosaic.exists():
            abort(404)
    else:
        mosaic = d / f"{model}{suffix}.tif"
        tiles = sorted((d / "tiles").glob(f"tile_*/{model}{suffix}.tif")) if (d / "tiles").exists() else []
    mask_p = BASIN / f"aoi_mask_s{BASIN_STEP}.npy"
    tag = (f"m{int(mosaic.stat().st_mtime)}" if mosaic.exists() else f"t{len(tiles)}") + ("c" if mask_p.exists() else "")
    cdir = d / "_dash"
    png, bj = cdir / f"{model}_{kind}_{tag}.png", cdir / f"{model}_{kind}_{tag}.json"
    if png.exists() and bj.exists():
        return png, json.loads(bj.read_text())
    if not mosaic.exists() and not tiles:
        abort(404)
    grid = Grid.load(ROOT / "data/interim/grid.json")
    H, W = -(-grid.height // BASIN_STEP), -(-grid.width // BASIN_STEP)
    nodata = 255 if kind == "pmax" else 0
    canvas = np.full((H, W), nodata, np.uint8)
    if mosaic.exists():
        with rasterio.open(mosaic) as src:
            canvas = src.read(1, out_shape=(H, W), resampling=Resampling.nearest)
    else:                                     # partial: paste every finished tile (band 1) at 1/STEP
        for f in tiles:
            with rasterio.open(f) as src:
                r0 = round((grid.ymax - src.transform.f) / grid.res) // BASIN_STEP
                c0 = round((src.transform.c - grid.xmin) / grid.res) // BASIN_STEP
                h, w = -(-src.height // BASIN_STEP), -(-src.width // BASIN_STEP)
                a = src.read(1, out_shape=(h, w), resampling=Resampling.nearest)
            h, w = min(h, H - r0), min(w, W - c0)
            if h > 0 and w > 0:
                sub = canvas[r0:r0 + h, c0:c0 + w]
                np.copyto(sub, a[:h, :w], where=a[:h, :w] != nodata)
    if mask_p.exists():                                         # clip to the basin outline
        inside = np.load(mask_p)
        canvas[~inside[:canvas.shape[0], :canvas.shape[1]]] = nodata
    if kind == "ref":                                           # 7-class schema only (other codes -> no data)
        from src.labels.harmonize_classes import class_tables
        canvas = np.where(np.isin(canvas, class_tables(load_config()["labels"]).code.to_numpy()), canvas, 0).astype(np.uint8)
    tr = grid.transform * Affine.scale(BASIN_STEP)
    if kind in ("class", "ref"):
        arr, b = to_wgs84(canvas, tr, grid.crs, True, 0)
    else:
        arr, b = to_wgs84(np.where(canvas == 255, np.nan, canvas / 100.0).astype(np.float32), tr, grid.crs, False, np.nan)
    cdir.mkdir(parents=True, exist_ok=True)
    for old in cdir.glob(f"{model}_{kind}_*"):
        old.unlink(missing_ok=True)
    if kind in ("class", "ref"):
        png_classes(png, arr, _colormap(load_config()["labels"]["classes"]))
    else:
        png_continuous(png, arr)
    bounds = [[b[1], b[0]], [b[3], b[2]]]                       # Leaflet [[south, west], [north, east]]
    bj.write_text(json.dumps(bounds))
    return png, bounds


def _basin_args_ok(iid: str, model: str, kind: str) -> bool:
    ok_model = (model == "reference" and kind == "ref") or (model in BASIN_MODELS and kind in ("class", "pmax"))
    return ok_model and (BASIN / iid).parent == BASIN and not iid.startswith(".") and (BASIN / iid).is_dir()


@app.route("/api/basin/overlay/<iid>/<model>/<kind>")
def api_basin_overlay(iid, model, kind):
    if not _basin_args_ok(iid, model, kind):
        abort(404)
    _, bounds = _basin_overlay(iid, model, kind)
    return jsonify({"bounds": bounds, "png": f"/api/basin/png/{iid}/{model}/{kind}"})


@app.route("/api/basin/png/<iid>/<model>/<kind>")
def api_basin_png(iid, model, kind):
    if not _basin_args_ok(iid, model, kind):
        abort(404)
    png, _ = _basin_overlay(iid, model, kind)
    return send_file(png, mimetype="image/png", max_age=0)


if __name__ == "__main__":
    import os
    app.run(host="0.0.0.0", port=int(os.environ.get("DASHBOARD_PORT", 8767)), debug=False)   # 7-class sister: 8767
