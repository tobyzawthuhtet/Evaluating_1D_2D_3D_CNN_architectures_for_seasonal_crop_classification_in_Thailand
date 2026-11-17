"""Progress manifests read by the dashboard (outputs/progress/<stage>.json).

Every long-running stage reports through ``Progress``; files are written
atomically (tmp + rename) so the dashboard never reads a half-written file.
Optional ``items`` carry per-unit status with WGS84 bounds (e.g. per tile or
chunk), which the dashboard draws on the map.

Runs on several machines share the NAS project folder, so each run writes its
own file ``<stage>@<host>.<pid>.json``; the dashboard merges the runs of a stage. A
heartbeat thread refreshes ``updated`` every 30 s so a dead run is visible.
"""
from __future__ import annotations

import atexit
import json
import os
import socket
import threading
import time
from pathlib import Path

from .config import ensure_dir

PROGRESS_DIR = "outputs/progress"
HOST = socket.gethostname()
HEARTBEAT_S = 30


class Progress:
    def __init__(self, stage: str, total: int, group: str = "pipeline", meta: dict | None = None):
        self.path = ensure_dir(PROGRESS_DIR) / f"{stage}@{HOST}.{os.getpid()}.json"
        self._lock = threading.Lock()
        self.state = {
            "stage": stage, "group": group, "status": "running", "total": int(total), "done": 0,
            "current": "", "message": "", "started": time.time(), "updated": time.time(),
            "heartbeat": time.time(), "host": HOST, "pid": os.getpid(), "items": {}, "meta": meta or {},
        }
        self._write()
        atexit.register(self._on_exit)
        threading.Thread(target=self._beat, daemon=True).start()

    def _beat(self) -> None:
        while self.state["status"] == "running":
            time.sleep(HEARTBEAT_S)
            if self.state["status"] == "running":
                self.state["heartbeat"] = time.time()
                self._write(touch=False)

    def _on_exit(self) -> None:
        # process ended (crash, kill via SystemExit, or forgot finish) while still running
        if self.state["status"] == "running":
            self.finish("failed", self.state.get("message") or "process exited before finishing")

    def _write(self, touch: bool = True) -> None:
        with self._lock:
            if touch:
                self.state["updated"] = self.state["heartbeat"] = time.time()
            tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(self.state, default=str))
            tmp.replace(self.path)

    def step(self, current: str = "", n: int = 1, message: str = "") -> None:
        self.state["done"] = min(self.state["total"], self.state["done"] + n)
        self.state["current"] = current
        if message:
            self.state["message"] = message
        self._write()

    def item(self, key: str, status: str, bounds_wgs84=None, **extra) -> None:
        it = self.state["items"].setdefault(key, {})
        it.update({"status": status, **extra})
        if bounds_wgs84 is not None:
            it["bounds"] = [float(b) for b in bounds_wgs84]
        self._write()

    def finish(self, status: str = "done", message: str = "") -> None:
        self.state["status"] = status
        if status == "done":
            self.state["done"] = self.state["total"]
        if message:
            self.state["message"] = message
        self._write()

    def fail(self, message: str) -> None:
        self.finish("failed", message)


def read_all(progress_dir: str | Path) -> list[dict]:
    out = []
    for p in sorted(Path(progress_dir).glob("*.json")):
        try:
            out.append(json.loads(p.read_text()))
        except (json.JSONDecodeError, OSError):
            continue
    return out


# --------------------------------------------------------------------------- worker events
# Worker processes cannot share the parent's Progress object, so each process
# appends status events for spatial units (S2 tiles, S1 scenes, 5 km blocks) to
# its own JSON-lines file: outputs/progress/events/<stage>/<pid>.jsonl.
# The dashboard keeps the latest event per unit.
EVENTS_DIR = "outputs/progress/events"


def unit_event(stage: str, unit: str, status: str, **extra) -> None:
    d = ensure_dir(f"{EVENTS_DIR}/{stage}")
    rec = {"unit": unit, "status": status, "t": time.time(), "pid": os.getpid(), "host": HOST, **extra}
    with open(d / f"{HOST}_{os.getpid()}.jsonl", "a") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")


def reset_events(stage: str) -> None:
    d = ensure_dir(f"{EVENTS_DIR}/{stage}")
    for f in d.glob("*.jsonl"):
        f.unlink()


def latest_unit_status(stage_dir: str | Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for f in Path(stage_dir).glob("*.jsonl"):
        try:
            lines = f.read_text().splitlines()
        except OSError:
            continue
        for ln in lines:
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue          # line being written
            u = r.get("unit")
            if u is None:
                continue
            prev = out.get(u)
            if prev is None or r["t"] >= prev["t"]:
                out[u] = {**(prev or {}), **r}
    return out
