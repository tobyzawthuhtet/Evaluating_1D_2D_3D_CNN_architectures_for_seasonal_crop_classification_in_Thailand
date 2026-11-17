"""Seasonal maps for the inference sample sites (brief Part 20).

For one season instance and one site (a square window of the 10 m grid), every pixel is the anchor
of its own 8 x 8 patch (stride 1). Preprocessing is EXACTLY the training preprocessing, applied once
per pixel instead of once per patch (gap filling, zero-phase smoothing and standardisation act per
pixel and band, so cutting patches afterwards gives identical inputs):
    cube window (+ 4 px halo) -> physical units -> linear gap fill + zero-phase Butterworth
    -> standardise with the season's TRAINING statistics -> NaN -> 0 -> fp16
DoY v3 features use the 8 x 8 patch-mean NDVI (uniform filter, same r-4..r+3 footprint) and the
anchor's actual S2 observation days, current season only - as in training.

Products per (instance, site, model): original map (all classes), crop-constrained map (Unknown Crops; a no-op in the 7-class schema
replaced by the most likely crop), max probability, margin (top1 - top2), plus a per-(instance, site)
valid mask (>= 1 S2 and >= 1 S1 observation at the anchor), reference labels and partition. Metrics
against the reference use held-out (val + test) labelled pixels only.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from numpy.lib.stride_tricks import sliding_window_view
from rasterio.transform import Affine
from scipy import ndimage

from ..common.config import resolve
from ..common.grid import Grid
from ..features.patches import NODATA, fill_and_smooth, open_cube, to_physical
from ..features.phenology_v3 import detect_all
from .inference import crop_constrained, margin
from .metrics import classification_metrics

HALO = 4
STRIP = 128            # rows per preprocessing strip (memory)


def site_window(site: dict, block_px: int = 500) -> tuple[int, int, int]:
    return site["block_row0"] * block_px, site["block_col0"] * block_px, site["size_blocks"] * block_px


def preprocess_window(raw: np.ndarray, stats: dict, smoothing: dict) -> np.ndarray:
    """raw (T, 6, H, W) int16 -> standardised fp16 (T, 6, H, W), per pixel, in row strips."""
    T, B, H, W = raw.shape
    m = np.asarray(stats["mean"], np.float32)[None, :, None, None]
    s = np.asarray(stats["std"], np.float32)[None, :, None, None]
    out = np.empty((T, B, H, W), np.float16)
    for a in range(0, H, STRIP):
        x = fill_and_smooth(to_physical(raw[None, :, :, a:a + STRIP], list(range(B))), smoothing)[0]
        x = x.astype(np.float16).astype(np.float32)          # the cache stores physical fp16 before standardising
        out[:, :, a:a + STRIP] = np.nan_to_num((x - m) / s, nan=0.0).astype(np.float16)
    return out


def patch_mean_ndvi_window(ndvi_raw: np.ndarray) -> np.ndarray:
    """(T, H, W) int16 NDVI x1e4 -> (T, H-7, W-7) mean of the valid pixels of every 8 x 8 window (NaN if none).

    Output [i, j] is the window ndvi_raw[:, i:i+8, j:j+8], i.e. the footprint r-4..r+3 of anchor r = i + 4.
    Exact integer box sums, then the same arithmetic as phenology_v3.patch_series (bit-identical).
    """
    def box(a):
        c = np.zeros((a.shape[0], a.shape[1] + 1, a.shape[2] + 1), np.int64)
        c[:, 1:, 1:] = a.cumsum(1).cumsum(2)
        return c[:, 8:, 8:] - c[:, :-8, 8:] - c[:, 8:, :-8] + c[:, :-8, :-8]

    valid = ndvi_raw != NODATA
    cnt = box(valid.astype(np.int64))
    tot = box(np.where(valid, ndvi_raw, 0).astype(np.int64)).astype(np.float32)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1) / 1e4, np.nan).astype(np.float32)


def doy_features(raw: np.ndarray, obs: np.ndarray, size: int, week_off: list[int], start_day: int,
                 season_days: int, pcfg: dict, workers: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """DoY v3 features for the size x size anchors of a window (raw/obs carry the halo)."""
    T = raw.shape[0]
    pm = patch_mean_ndvi_window(raw[:, 0])[:, :size, :size]                                # (T, s, s)
    od = obs[:, 0, HALO:HALO + size, HALO:HALO + size].astype(np.float32)                  # S2 obs day
    wk = np.asarray(week_off[:T], np.float32)[:, None, None] + 3.0
    day = np.where((od != NODATA) & (od >= 0), od, wk)
    dates = (start_day + day).reshape(T, -1).T.astype(np.float64)
    vals = pm.reshape(T, -1).T
    s0 = np.full(len(vals), float(start_day))
    feats, prov, _, _ = detect_all(dates, vals, s0, s0 + min(7 * T, season_days), pcfg, workers=workers)
    return feats, prov


def iter_patches(z: np.ndarray, size: int, batch: int):
    """Yield (flat anchor index, patches (B, T, 6, 8, 8) fp16) over the size x size anchors; z has the halo."""
    win = sliding_window_view(z, (8, 8), axis=(2, 3))            # (T, 6, H-7, W-7, 8, 8), no copy
    n = size * size
    for a in range(0, n, batch):
        idx = np.arange(a, min(n, a + batch))
        ii, jj = idx // size, idx % size                          # anchor (i, j) -> window index (i, j)
        p = win[:, :, ii, jj]                                     # (T, 6, B, 8, 8)
        yield idx, np.ascontiguousarray(np.moveaxis(p, 2, 0))


# --------------------------------------------------------------------------- outputs
def _colormap(classes: list[dict]) -> dict:
    cm = {0: (0, 0, 0, 0)}
    for c in classes:
        h = c["color"].lstrip("#")
        cm[c["code"]] = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4)) + (255,)
    return cm


def write_tif(path: Path, arrs: list[np.ndarray], transform: Affine, crs, dtype: str, nodata, descriptions: list[str],
              colormap: dict | None = None) -> None:
    prof = dict(driver="GTiff", height=arrs[0].shape[0], width=arrs[0].shape[1], count=len(arrs), dtype=dtype,
                crs=crs, transform=transform, nodata=nodata, compress="deflate", tiled=True, blockxsize=256,
                blockysize=256)
    tmp = path.with_suffix(".part.tif")
    with rasterio.open(tmp, "w", **prof) as dst:
        for k, a in enumerate(arrs, 1):
            dst.write(a.astype(dtype), k)
            dst.set_band_description(k, descriptions[k - 1])
        if colormap:
            dst.write_colormap(1, colormap)
    tmp.replace(path)


def to_wgs84(arr: np.ndarray, transform: Affine, crs, categorical: bool, nodata):
    """Warp a site raster to EPSG:4326 (exact Leaflet imageOverlay alignment). Returns (array, bounds w,s,e,n)."""
    from rasterio.enums import Resampling
    from rasterio.warp import calculate_default_transform, reproject

    h, w = arr.shape
    left, top = transform.c, transform.f
    right, bottom = left + w * transform.a, top + h * transform.e
    dt, dw, dh = calculate_default_transform(crs, "EPSG:4326", w, h, left, bottom, right, top)
    out = np.full((dh, dw), nodata, arr.dtype)
    reproject(arr, out, src_transform=transform, src_crs=crs, dst_transform=dt, dst_crs="EPSG:4326",
              src_nodata=nodata, dst_nodata=nodata,
              resampling=Resampling.nearest if categorical else Resampling.bilinear)
    return out, (dt.c, dt.f + dh * dt.e, dt.c + dw * dt.a, dt.f)


def png_classes(path: Path, codes: np.ndarray, cmap: dict) -> None:
    from PIL import Image

    rgba = np.zeros(codes.shape + (4,), np.uint8)
    for c, col in cmap.items():
        if c:
            rgba[codes == c] = col
    Image.fromarray(rgba, "RGBA").save(path, optimize=True)


def png_continuous(path: Path, v: np.ndarray, vmin: float = 0.0, vmax: float = 1.0, cmap: str = "viridis") -> None:
    import matplotlib
    from PIL import Image

    ok = np.isfinite(v)
    rgba = (matplotlib.colormaps[cmap](np.clip((np.nan_to_num(v) - vmin) / (vmax - vmin), 0, 1)) * 255).astype(np.uint8)
    rgba[~ok] = 0
    Image.fromarray(rgba, "RGBA").save(path, optimize=True)


def png_partition(path: Path, part: np.ndarray) -> None:
    """Outline-only partition map: train blue, val orange, test red (block edges)."""
    from PIL import Image

    col = {1: (76, 120, 168, 255), 2: (245, 133, 24, 255), 3: (228, 87, 86, 255)}
    edge = np.zeros(part.shape, bool)
    edge[1:, :] |= part[1:, :] != part[:-1, :]
    edge[:, 1:] |= part[:, 1:] != part[:, :-1]
    edge = ndimage.binary_dilation(edge, iterations=2)
    rgba = np.zeros(part.shape + (4,), np.uint8)
    for k, c in col.items():
        rgba[edge & (part == k)] = c
    Image.fromarray(rgba, "RGBA").save(path, optimize=True)


# --------------------------------------------------------------------------- one (instance, site)
def model_key(spec: dict) -> str:
    # maps of other experiments sit next to the A maps, with experiment and week count: <model>[_v<variant>]_inc_T14
    exp = spec.get("experiment", "A")
    return spec["model"] + (f"_v{spec['variant']}" if spec["variant"] else "") + (
        "" if exp == "A" else f"_{exp.lower()}_T{int(spec['T']):02d}")


def read_window(g, r0: int, c0: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    """data (T, 6, size+8, size+8) and obs_day (T, 2, ...) with a 4 px halo (NODATA outside the grid)."""
    d, o = g["data"], g["obs_day"]
    T, B, H, W = d.shape
    n = size + 2 * HALO
    raw = np.full((T, B, n, n), NODATA, np.int16)
    obs = np.full((T, o.shape[1], n, n), NODATA, np.int16)
    a0, a1 = max(0, r0 - HALO), min(H, r0 + size + HALO)
    b0, b1 = max(0, c0 - HALO), min(W, c0 + size + HALO)
    for k in range(5):
        try:
            raw[:, :, a0 - r0 + HALO:a1 - r0 + HALO, b0 - c0 + HALO:b1 - c0 + HALO] = d[:, :, a0:a1, b0:b1]
            obs[:, :, a0 - r0 + HALO:a1 - r0 + HALO, b0 - c0 + HALO:b1 - c0 + HALO] = o[:, :, a0:a1, b0:b1]
            break
        except (OSError, RuntimeError):
            if k == 4:
                raise
            time.sleep(5 * (k + 1))
    return raw, obs


def read_grid_window(path: Path, r0: int, c0: int, size: int) -> np.ndarray:
    from rasterio.windows import Window

    with rasterio.open(path) as src:
        return src.read(1, window=Window(c0, r0, size, size), boundless=True, fill_value=0)


def predict_site(iid: str, site: dict, runs: pd.DataFrame, cfg: dict, out: Path, device, log=print,
                 skip: set[str] = frozenset(), on_model=None) -> list[dict]:
    """All season-matched models for one (instance, site); writes products into ``out`` (local dir).

    runs: rows of outputs/results/runs@*.csv for this season. Returns the per-model metric dicts.
    """
    from ..features.store import ProcessedStore
    from ..labels.harmonize_classes import class_tables
    from .loader import load_predictor

    season = iid.split("_")[0]
    grid = Grid.load(resolve("data/interim/grid.json"))
    classes = cfg["labels"]["classes"]
    tab = class_tables(cfg["labels"])          # honours include_unknown_crops (7-class: no Unknown Crops output)
    codes, names = tab.code.tolist(), tab.name.tolist()
    cmap = _colormap(classes)
    icfg = cfg["experiments"]["inference"]
    batch = int(icfg.get("batch_size", 8192))
    held = {"train": 1, "val": 2, "test": 3}
    held_codes = [held[p] for p in icfg.get("metrics_on_partitions", ["val", "test"])]
    smoothing = cfg["preprocessing"]["smoothing"]
    pcfg = cfg["preprocessing"]["phenology"]

    r0, c0, size = site_window(site, int(cfg["experiments"]["spatial_split"]["block_size_m"] / grid.res))
    tr = grid.transform * Affine.translation(c0, r0)
    crs = grid.crs
    t0 = time.time()
    g = open_cube(iid)
    week_off = list(g.attrs["week_offset_days"])
    start_day = (pd.Timestamp(g.attrs["season_start"]) - pd.Timestamp("1970-01-01")).days
    meta = json.loads(resolve(f"data/processed/samples/{season}_meta.json").read_text())
    raw, obs = read_window(g, r0, c0, size)
    log(f"{iid}/{site['name']}: window {raw.shape} read in {time.time() - t0:.0f}s")

    # ---- per-site layers (shared by every model) --------------------------------------------
    rr, cc = np.mgrid[r0:r0 + size, c0:c0 + size]
    inside = (rr >= 4) & (rr < grid.height - 3) & (cc >= 4) & (cc < grid.width - 3)
    anc = raw[:, :, HALO:HALO + size, HALO:HALO + size]
    valid = inside & (anc[:, 0] != NODATA).any(0) & (anc[:, 4] != NODATA).any(0)
    ref = read_grid_window(resolve(f"data/interim/harmonized_labels/{iid}/labels.tif"), r0, c0, size)
    part = read_grid_window(resolve("data/processed/spatial_splits/partition.tif"), r0, c0, size)
    lut = np.full(256, -1, np.int64)
    lut[codes] = np.arange(len(codes))
    yref = lut[ref]
    heldout = valid & (yref >= 0) & np.isin(part, held_codes)
    if not (out / "valid.tif").exists():
        write_tif(out / "valid.tif", [valid.astype(np.uint8)], tr, crs, "uint8", None, ["valid"])
        write_tif(out / "reference.tif", [np.where(yref >= 0, ref, 0).astype(np.uint8)], tr, crs, "uint8", 0,
                  ["reference"], cmap)
        write_tif(out / "partition.tif", [part], tr, crs, "uint8", None, ["partition 1 train 2 val 3 test 0 buffer"])
        a, b = to_wgs84(np.where(yref >= 0, ref, 0).astype(np.uint8), tr, crs, True, 0)
        png_classes(out / "reference.png", a, cmap)
        a, _ = to_wgs84(part, tr, crs, True, 0)
        png_partition(out / "partition.png", a)
        (out / "bounds.json").write_text(json.dumps({"west": b[0], "south": b[1], "east": b[2], "north": b[3],
                                                     "crs": str(crs), "transform": list(tr)[:6], "size": size}))
        (out / "site.json").write_text(json.dumps({
            "instance": iid, "site": site["name"], "row0": r0, "col0": c0, "size": size,
            "valid_fraction": float(valid.mean()), "n_heldout_labelled": int(heldout.sum()),
            "heldout_partitions": icfg.get("metrics_on_partitions", ["val", "test"]),
            "reference_counts": {names[k]: int((yref[valid] == k).sum()) for k in range(len(codes))}}, indent=1))

    # ---- models, grouped by the T' they were trained with ------------------------------------
    results = []
    for T, grp in runs.groupby("T_use"):
        T = int(T)
        todo = []
        for _, row in grp.iterrows():
            predict, spec = load_predictor(row, cfg, len(codes), device, batch_size=batch)
            if model_key(spec) not in skip:
                todo.append((predict, spec))
        if not todo:
            continue
        stats = ProcessedStore(season, smoothing, log=log, mode="nas").ensure(T)
        t1 = time.time()
        z = preprocess_window(raw[:T], stats, smoothing)
        log(f"{iid}/{site['name']} T={T}: preprocessed in {time.time() - t1:.0f}s")
        doy = None
        if any(sp["model"] == "cnn3d_doy" for _, sp in todo):
            t1 = time.time()
            doy, _ = doy_features(raw[:T], obs[:T], size, week_off, start_day, meta["season_days"], pcfg)
            log(f"{iid}/{site['name']} T={T}: DoY v3 in {time.time() - t1:.0f}s (detected green {doy[:, 3].mean():.0%} "
                f"peak {doy[:, 4].mean():.0%} sen {doy[:, 5].mean():.0%})")
        n = size * size
        probs = {model_key(sp): np.zeros((n, len(codes)), np.float16) for _, sp in todo}
        secs = {k: 0.0 for k in probs}
        vflat = valid.ravel()
        for idx, xb in iter_patches(z, size, batch):
            keep = vflat[idx]
            if not keep.any():
                continue
            idx, xb = idx[keep], xb[keep]
            for predict, sp in todo:
                t2 = time.time()
                probs[model_key(sp)][idx] = predict(xb, None if doy is None else doy[idx])
                secs[model_key(sp)] += time.time() - t2
        del z
        for predict, sp in todo:
            k = model_key(sp)
            p = probs.pop(k).astype(np.float32)
            orig, cons = crop_constrained(p, codes)
            pmax, mg = p.max(1), margin(p)
            orig = np.where(vflat, orig, 0).reshape(size, size).astype(np.uint8)
            cons = np.where(vflat, cons, 0).reshape(size, size).astype(np.uint8)
            pmax = np.where(vflat, pmax, np.nan).reshape(size, size).astype(np.float32)
            mg = np.where(vflat, mg, np.nan).reshape(size, size).astype(np.float32)
            write_tif(out / f"{k}.tif", [orig, cons], tr, crs, "uint8", 0, ["original", "crop_constrained"], cmap)
            write_tif(out / f"{k}_conf.tif", [pmax, mg], tr, crs, "float32", np.nan, ["max_probability", "margin"])
            for kind, arr, cat in (("orig", orig, True), ("cons", cons, True), ("pmax", pmax, False), ("margin", mg, False)):
                a, _ = to_wgs84(arr, tr, crs, cat, 0 if cat else np.nan)
                (png_classes(out / f"{k}__{kind}.png", a, cmap) if cat else png_continuous(out / f"{k}__{kind}.png", a))
            lab = lut[orig[heldout]]
            m = classification_metrics(yref[heldout], lab, names) if heldout.any() else {}
            known = heldout & (ref != 12) if 12 in codes else heldout   # reference Unknown Crops (code 12) excluded, if in the schema
            mk = classification_metrics(yref[known], lut[cons[known]], names) if known.any() else {}
            nv = max(1, int(valid.sum()))
            rec = {"instance": iid, "site": site["name"], "model_key": k, "model": sp["model"], "variant": sp["variant"],
                   "run_id": sp["run_id"], "T_use": T, "n_valid": int(valid.sum()), "n_heldout": int(heldout.sum()),
                   "inference_seconds": secs[k],
                   "area_share_original": {names[i]: float((orig == c).sum() / nv) for i, c in enumerate(codes)},
                   "area_share_constrained": {names[i]: float((cons == c).sum() / nv) for i, c in enumerate(codes)},
                   "mean_max_probability": float(np.nanmean(pmax)), "metrics_heldout": m,
                   "metrics_heldout_known_constrained": mk}
            (out / f"{k}.json").write_text(json.dumps(rec, indent=1, default=float))
            results.append(rec)
            log(f"{iid}/{site['name']}/{k}: held-out OA {m.get('overall_accuracy', float('nan')):.3f} "
                f"macro-F1 {m.get('macro_f1', float('nan')):.3f} ({secs[k]:.0f}s)")
            if on_model:
                on_model(k, rec)
    return results
