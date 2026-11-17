#!/usr/bin/env python
"""Integrity check after moving the project to another machine (read-only; writes only the report).

    python scripts/verify_migration.py [--workers 8]

Checks
  1. checksums   every file with a <file>.sha256 sidecar (samples, caches, site predictions ...) is
                 re-hashed and compared (SHA-256 written when the file was published)
  2. arrays      every .npy opens (header + last element read); every .parquet / .csv / .json parses
  3. cubes       the 6 seasonal zarr cubes open, attributes are complete, chunk files are counted and
                 a random sample of chunks decodes; bad chunks are listed
  4. rasters     every GeoTIFF opens; small rasters are read fully, large ones in 4 windows
  5. code        every module under src/ imports, every script compiles, the test suite runs
  6. models      every trained run of outputs/results (Experiment A) loads through the shared loader
                 and predicts 64 cached validation samples; INC checkpoints / RF pickles load
  7. paths       absolute paths in configs / scripts / result tables / MLflow that do not exist here
Output: outputs/reports/migration_check/report.md and report.json (+ the job log).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import py_compile
import random
import re
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs/reports/migration_check"
SKIP_DIRS = {"__pycache__", ".git", ".ipynb_checkpoints"}


def walk(base: Path, pattern: str):
    for p in base.rglob(pattern):
        if not SKIP_DIRS & set(p.parts):
            yield p


def sha256(path: str, chunk: int = 64 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def _check_sum(side: str):
    f = side[: -len(".sha256")]
    try:
        if not os.path.exists(f):
            return side, "missing file", 0
        ref = Path(side).read_text().strip().split()[0]
        ok = sha256(f) == ref
        return side, "ok" if ok else "MISMATCH", os.path.getsize(f)
    except Exception as e:
        return side, f"error {e!r}", 0


def check_checksums(workers: int) -> dict:
    sides = sorted(str(p) for p in walk(ROOT, "*.sha256"))
    res = {"n": len(sides), "bytes": 0, "bad": []}
    with ProcessPoolExecutor(workers) as ex:
        for side, st, size in ex.map(_check_sum, sides, chunksize=4):
            res["bytes"] += size
            if st != "ok":
                res["bad"].append({"file": os.path.relpath(side[:-7], ROOT), "status": st})
    return res


def _check_table(p: str):
    import numpy as np
    import pandas as pd

    try:
        if p.endswith(".npy"):
            a = np.load(p, mmap_mode="r")
            _ = np.asarray(a.reshape(-1)[-1]) if a.size else None
            return p, "ok", list(a.shape)
        if p.endswith(".npz"):
            z = np.load(p)
            return p, "ok", {k: list(z[k].shape) for k in z.files}
        if p.endswith(".parquet"):
            import pyarrow.parquet as pq

            t = pq.read_table(p)
            return p, "ok", t.num_rows
        if p.endswith(".csv"):
            return p, "ok", len(pd.read_csv(p))
        if p.endswith(".json") or p.endswith(".geojson"):
            json.loads(Path(p).read_text())
            return p, "ok", None
    except Exception as e:
        return p, f"error {type(e).__name__}: {str(e)[:150]}", None
    return p, "skip", None


def check_tables(workers: int) -> dict:
    files = []
    for base in ("data", "outputs", "models", "configs"):
        for pat in ("*.npy", "*.npz", "*.parquet", "*.csv", "*.json", "*.geojson"):
            files += [str(p) for p in walk(ROOT / base, pat) if "mlruns" not in p.parts]
    res = {"n": len(files), "bad": [], "by_type": {}}
    with ProcessPoolExecutor(workers) as ex:
        for p, st, _ in ex.map(_check_table, sorted(files), chunksize=16):
            ext = Path(p).suffix
            res["by_type"][ext] = res["by_type"].get(ext, 0) + 1
            if st != "ok":
                res["bad"].append({"file": os.path.relpath(p, ROOT), "status": st})
    return res


def _check_cube(path: str, n_sample: int = 200):
    import numpy as np
    import zarr

    out = {"cube": os.path.basename(path), "bad_chunks": []}
    try:
        g = zarr.open_group(path, mode="r")
        need = ["season_start", "season_end", "week_offset_days", "bands", "crs", "transform"]
        out["missing_attrs"] = [k for k in need if k not in g.attrs]
        for name in ("data", "obs_day"):
            a = g[name]
            grid = [int(np.ceil(s / c)) for s, c in zip(a.shape, a.chunks)]
            n_exp = int(np.prod(grid))
            n_have = sum(1 for _ in Path(path, name).iterdir() if not _.name.startswith("."))
            out[name] = {"shape": list(a.shape), "chunks": list(a.chunks), "expected_chunks": n_exp,
                         "chunk_files": n_have}
            rng = random.Random(42)
            idx = [tuple(rng.randrange(n) for n in grid) for _ in range(n_sample)]
            for ix in idx:
                sl = tuple(slice(i * c, min((i + 1) * c, s)) for i, c, s in zip(ix, a.chunks, a.shape))
                try:
                    v = a[sl]
                    if v.dtype.kind in "iu" and v.size == 0:
                        raise ValueError("empty")
                except Exception as e:
                    out["bad_chunks"].append({"array": name, "chunk": ".".join(map(str, ix)), "error": str(e)[:120]})
            out[name]["sampled"] = n_sample
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def check_cubes(workers: int) -> list:
    cubes = sorted(glob.glob(str(ROOT / "data/processed/cubes/*.zarr")))
    with ProcessPoolExecutor(min(workers, len(cubes) or 1)) as ex:
        return list(ex.map(_check_cube, cubes))


def _check_raster(p: str):
    import rasterio
    from rasterio.windows import Window

    try:
        with rasterio.open(p) as s:
            n = s.width * s.height
            if n <= 25_000_000:
                for b in range(1, s.count + 1):
                    s.read(b)
            else:
                w, h = s.width, s.height
                for c, r in ((0, 0), (w // 2, h // 2), (w - 512, 0), (0, h - 512)):
                    s.read(1, window=Window(max(0, c), max(0, r), min(512, w), min(512, h)))
            return p, "ok", f"{s.width}x{s.height}x{s.count} {s.crs}"
    except Exception as e:
        return p, f"error {type(e).__name__}: {str(e)[:150]}", None


def check_rasters(workers: int) -> dict:
    files = sorted(str(p) for base in ("data", "outputs") for p in walk(ROOT / base, "*.tif")
                   if not p.name.endswith(".part.tif"))
    res = {"n": len(files), "bad": []}
    with ProcessPoolExecutor(workers) as ex:
        for p, st, _ in ex.map(_check_raster, files, chunksize=4):
            if st != "ok":
                res["bad"].append({"file": os.path.relpath(p, ROOT), "status": st})
    return res


def check_code() -> dict:
    import importlib

    res = {"modules": 0, "import_errors": [], "scripts": 0, "compile_errors": []}
    for p in sorted(walk(ROOT / "src", "*.py")):
        mod = ".".join(p.relative_to(ROOT).with_suffix("").parts)
        if mod.endswith("__init__"):
            mod = mod[: -len(".__init__")]
        res["modules"] += 1
        try:
            importlib.import_module(mod)
        except Exception as e:
            res["import_errors"].append({"module": mod, "error": f"{type(e).__name__}: {str(e)[:200]}"})
    for p in sorted(list(walk(ROOT / "scripts", "*.py")) + list(walk(ROOT / "dashboard", "*.py"))):
        res["scripts"] += 1
        try:
            import tempfile

            with tempfile.TemporaryDirectory() as td:
                py_compile.compile(str(p), doraise=True, cfile=os.path.join(td, "x.pyc"))
        except Exception as e:
            res["compile_errors"].append({"script": str(p.relative_to(ROOT)), "error": str(e)[:200]})
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], cwd=ROOT,
                       capture_output=True, text=True, timeout=3600)
    res["pytest_rc"] = r.returncode
    res["pytest_tail"] = (r.stdout + r.stderr).strip().splitlines()[-15:]
    return res


def _expA_one(row: dict) -> dict:
    import numpy as np
    import torch

    from src.common.config import load_config
    from src.evaluation.loader import load_predictor

    cfg = load_config()
    cache = ROOT / "data/processed/samples/cache"
    import pandas as pd

    row = pd.Series(row)
    rec = {"run_id": row.run_id}
    if True:
        try:
            predict, spec = load_predictor(row, cfg, 8, torch.device("cpu"), batch_size=64)
            x = np.load(cache / f"{row.season}_T{int(row.T_use):02d}_val.npy", mmap_mode="r")[:64]
            d = np.load(cache / f"{row.season}_T{int(row.T_use):02d}_val_doy_v3.npy")[:64]
            p = predict(np.asarray(x), d)
            ok = p.shape == (64, 8) and np.allclose(p.sum(1), 1, atol=1e-3) and np.isfinite(p).all()
            rec["status"] = "ok" if ok else f"bad output {p.shape}"
            # the stored validation probabilities must be reproduced for these samples
            vp = Path(spec["model_dir"]) / "val_probs.npz"
            if vp.exists():
                ref = np.load(vp)["probs"][:64].astype(np.float32)
                rec["max_abs_diff_vs_stored_val_probs"] = float(np.abs(ref - p).max())
        except Exception as e:
            rec["status"] = f"error {type(e).__name__}: {str(e)[:200]}"
    return rec


def _load_one(p: str) -> dict:
    import warnings

    rec = {"file": os.path.relpath(p, ROOT)}
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            if p.endswith(".pt"):
                import torch

                torch.load(p, map_location="cpu", weights_only=False)["model"]
            else:
                import joblib

                joblib.load(p)
        rec["warnings"] = sorted({type(x.message).__name__ for x in w if "Version" in type(x.message).__name__})
        rec["status"] = "ok"
    except Exception as e:
        rec["status"] = f"error {type(e).__name__}: {str(e)[:150]}"
    return rec


def check_models(workers: int = 4) -> dict:
    """Every model in its own short-lived process (maxtasksperchild=1): memory is released each time."""
    import pandas as pd

    fs = sorted((ROOT / "outputs/results").glob("runs*.csv"))
    runs = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates("run_id") if fs else pd.DataFrame()
    res = {}
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(2, maxtasksperchild=1) as pool:    # RF models are several GB each
        res["expA"] = pool.map(_expA_one, [r.to_dict() for _, r in runs.iterrows()], chunksize=1)
    files = sorted(str(p) for p in walk(ROOT / "outputs/incremental_analysis", "best.pt"))
    files += sorted(str(p) for p in list(walk(ROOT / "models", "model.joblib"))
                    + list(walk(ROOT / "outputs/incremental_analysis", "model.joblib")))
    with mp.get_context("spawn").Pool(2, maxtasksperchild=1) as pool:
        loaded = pool.map(_load_one, files, chunksize=1)
    pt = [x for x in loaded if x["file"].endswith(".pt")]
    rf = [x for x in loaded if x["file"].endswith(".joblib")]
    res["inc_checkpoints"] = {"n": len(pt), "bad": [x for x in pt if x["status"] != "ok"]}
    res["rf_pickles"] = {"n": len(rf), "bad": [x for x in rf if x["status"] != "ok"],
                         "version_warnings": sorted({w for x in rf for w in x.get("warnings", [])})}
    return res


def check_paths() -> dict:
    """Absolute paths written in text files that do not exist on this machine."""
    pat = re.compile(r"(?<![\w.])(/(?:fs\d+|home|users_home|work|data|tmp|mnt)/[^\s\"'`,;:)\]}>]+)")
    files = [p for base in ("configs", "scripts", "src", "dashboard", "tests") for p in walk(ROOT / base, "*")
             if p.is_file() and p.suffix in (".py", ".yaml", ".yml", ".sh", ".lsf", ".html", ".md")]
    files += [ROOT / "README.md", ROOT / "environment.yml"]
    files += list((ROOT / "outputs/results").glob("*.csv")) + list(walk(ROOT / "outputs/incremental_analysis", "runs@*.csv"))
    missing = {}
    for f in files:
        try:
            txt = f.read_text(errors="ignore")
        except OSError:
            continue
        for m in set(pat.findall(txt)):
            m = m.rstrip(".")
            probe = m.split("{")[0].split("*")[0].rstrip("/") or "/"
            if not os.path.exists(probe):
                missing.setdefault(m, set()).add(str(f.relative_to(ROOT)))
    mlf = {}
    for meta in glob.glob(str(ROOT / "data/mlruns/*/meta.yaml")) + glob.glob(str(ROOT / "data/mlruns/*/*/meta.yaml")):
        t = Path(meta).read_text()
        for m in re.findall(r"file://(/[^\s]+?/mlruns)", t):
            mlf[m] = mlf.get(m, 0) + 1
    broken = []
    for dp, dn, fn in os.walk(ROOT):
        dn[:] = [d for d in dn if d not in SKIP_DIRS and d != ".envs"]
        for n in dn + fn:
            q = os.path.join(dp, n)
            if os.path.islink(q) and not os.path.exists(q):
                broken.append({"link": os.path.relpath(q, ROOT), "target": os.readlink(q)})
    return {"broken_symlinks": broken, "missing_paths": {k: sorted(v) for k, v in sorted(missing.items())},
            "mlflow_roots": mlf, "mlflow_root_exists": {k: os.path.exists(k) for k in mlf}}


def check_archives() -> list:
    out = []
    for a in sorted(ROOT.glob("*.tar.xz")):
        r = subprocess.run(["xz", "-t", str(a)], capture_output=True, text=True)
        out.append({"archive": a.name, "size_MB": round(a.stat().st_size / 1e6, 1),
                    "xz_test": "ok" if r.returncode == 0 else r.stderr.strip()[:200]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("LSB_DJOB_NUMPROC", 4)))
    ap.add_argument("--only", nargs="+", help="run only these checks; results are merged into the existing report")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    old = json.loads((OUT / "report.json").read_text()) if args.only and (OUT / "report.json").exists() else {}
    rep = {**old, "host": os.uname().nodename, "python": sys.version.split()[0], "root": str(ROOT)}
    timing = old.get("seconds", {})
    for name, fn in [("paths", check_paths), ("code", check_code), ("checksums", lambda: check_checksums(args.workers)),
                     ("tables", lambda: check_tables(args.workers)), ("cubes", lambda: check_cubes(args.workers)),
                     ("rasters", lambda: check_rasters(args.workers)), ("models", check_models),
                     ("archives", check_archives)]:
        if args.only and name not in args.only:
            continue
        t0 = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] {name} ...", flush=True)
        try:
            rep[name] = fn()
        except Exception:
            rep[name] = {"crashed": traceback.format_exc()[-1500:]}
        timing[name] = round(time.time() - t0, 1)
        print(f"[{time.strftime('%H:%M:%S')}] {name} done in {timing[name]} s", flush=True)
        (OUT / "report.json").write_text(json.dumps({**rep, "seconds": timing}, indent=1, default=str))
    rep["seconds"] = timing
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    # short markdown summary
    c, t, cu, r, m, co = (rep.get(k, {}) for k in ("checksums", "tables", "cubes", "rasters", "models", "code"))
    L = [f"# Migration check - {rep['host']} - {time.strftime('%Y-%m-%d %H:%M')}", "",
         f"- checksums: {c.get('n')} files, {c.get('bytes', 0) / 1e9:.1f} GB re-hashed, {len(c.get('bad', []))} problems",
         f"- tables: {t.get('n')} files {t.get('by_type')}, {len(t.get('bad', []))} problems",
         "- cubes: " + "; ".join(f"{x['cube']} chunks {x.get('data', {}).get('chunk_files')}/{x.get('data', {}).get('expected_chunks')}"
                                  f" bad {len(x.get('bad_chunks', []))}{' ERROR ' + x['error'] if 'error' in x else ''}" for x in (cu if isinstance(cu, list) else [])),
         f"- rasters: {r.get('n')} GeoTIFFs, {len(r.get('bad', []))} problems",
         f"- code: {co.get('modules')} modules ({len(co.get('import_errors', []))} import errors), {co.get('scripts')} scripts "
         f"({len(co.get('compile_errors', []))} compile errors), pytest rc {co.get('pytest_rc')}: {(co.get('pytest_tail') or [''])[-1]}",
         f"- models: Experiment A {sum(x['status'] == 'ok' for x in m.get('expA', []))}/{len(m.get('expA', []))} load+predict; "
         f"INC checkpoints {m.get('inc_checkpoints', {}).get('n')} ({len(m.get('inc_checkpoints', {}).get('bad', []))} bad); "
         f"RF pickles {m.get('rf_pickles', {}).get('n')} ({len(m.get('rf_pickles', {}).get('bad', []))} bad)",
         f"- missing absolute paths: {len(rep.get('paths', {}).get('missing_paths', {}))}; broken symlinks: "
         f"{len(rep.get('paths', {}).get('broken_symlinks', []))}",
         f"- archives: {rep.get('archives')}", "", "Details: report.json"]
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
