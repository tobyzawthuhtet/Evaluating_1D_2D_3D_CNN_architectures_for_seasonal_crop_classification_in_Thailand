#!/usr/bin/env python
"""Execute notebooks in place (outputs saved into the .ipynb), stopping at the first error.

Uses jupyter_client directly (nbconvert / papermill are not installed in the
shared environment). Each notebook gets a fresh kernel of this Python.

    python scripts/run_notebooks.py notebooks/00_*.ipynb notebooks/01_*.ipynb
    python scripts/run_notebooks.py --all              # the whole chain, in order
"""
from __future__ import annotations

import argparse
import queue
import sys
import time
from pathlib import Path

import nbformat
from jupyter_client.manager import start_new_kernel

ROOT = Path(__file__).resolve().parents[1]
# the kernel spec runs "python": make sure that is THIS environment's interpreter
import os

os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")


def run(path: Path, timeout: int = 7200) -> bool:
    nb = nbformat.read(path, as_version=4)
    km, kc = start_new_kernel(kernel_name="python3", cwd=str(ROOT / "notebooks"))
    ok = True
    t_nb = time.time()
    try:
        for i, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            cell.outputs = []
            t0 = time.time()
            msg_id = kc.execute(cell.source)
            while True:
                try:
                    msg = kc.get_iopub_msg(timeout=timeout)
                except queue.Empty:
                    cell.outputs.append(nbformat.v4.new_output("error", ename="Timeout", evalue=f"> {timeout}s",
                                                               traceback=[]))
                    ok = False
                    break
                if msg["parent_header"].get("msg_id") != msg_id:
                    continue
                t, c = msg["msg_type"], msg["content"]
                if t == "status" and c["execution_state"] == "idle":
                    break
                if t == "stream":
                    if cell.outputs and cell.outputs[-1].get("output_type") == "stream" and cell.outputs[-1].name == c["name"]:
                        cell.outputs[-1].text += c["text"]
                    else:
                        cell.outputs.append(nbformat.v4.new_output("stream", name=c["name"], text=c["text"]))
                elif t in ("display_data", "execute_result"):
                    o = nbformat.v4.new_output(t, data=c["data"], metadata=c.get("metadata", {}))
                    if t == "execute_result":
                        o.execution_count = c.get("execution_count")
                    cell.outputs.append(o)
                elif t == "error":
                    cell.outputs.append(nbformat.v4.new_output("error", ename=c["ename"], evalue=c["evalue"],
                                                               traceback=c["traceback"]))
                    ok = False
                elif t == "clear_output":
                    cell.outputs = []
            cell.execution_count = i + 1
            cell.metadata["execution_seconds"] = round(time.time() - t0, 1)
            print(f"  [{i:2d}] {cell.metadata['execution_seconds']:7.1f}s {'ok' if ok else 'ERROR'}", flush=True)
            nbformat.write(nb, path)               # save progress after every cell
            if not ok:
                break
    finally:
        kc.stop_channels()
        km.shutdown_kernel(now=True)
    nb.metadata["last_run"] = {"ok": ok, "seconds": round(time.time() - t_nb, 1),
                               "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    nbformat.write(nb, path)
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--timeout", type=int, default=7200, help="per-cell seconds")
    a = ap.parse_args()
    paths = sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.ipynb")) if a.all else [Path(p) for p in a.paths]
    for p in paths:
        print(f"== {p.name}", flush=True)
        if not run(p.resolve(), a.timeout):
            print(f"!! {p.name} failed - chain stopped", flush=True)
            sys.exit(1)
    print("all notebooks ran", flush=True)


if __name__ == "__main__":
    main()
