"""Per-epoch prediction previews (pattern of agroforestry_mapping: fixed tiles for a whole run,
so epoch-to-epoch figures are comparable).

* Windows: ``n`` square windows (``size`` px) inside VALIDATION blocks of the latest crop year of
  the season, chosen once (deterministically) for the richest mix of labelled classes - never in
  test blocks, so nothing about the held-out areas is looked at during training.
* Inputs: every pixel of a window is the anchor of its own 8x8 patch; patches are processed
  exactly like the training samples (truncate -> fill -> zero-phase smoothing -> standardise
  with the TRAINING statistics of that season / T').
* Figure: one row per window - mid-season NDVI, reference labels (unlabelled = white),
  prediction, max probability; title carries the window accuracy on labelled pixels.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..common.config import resolve
from ..features.patches import fill_and_smooth, to_physical
from ..features.phenology import patch_mean_ndvi, phenology_features, week_positions

NODATA = -32768


def choose_windows(season: str, cfg: dict, n: int = 3, size: int = 128) -> list[dict]:
    """Validation windows with the most labelled classes (cached in data/processed/preview_windows.json)."""
    p = resolve("data/processed/preview_windows.json")
    cache = json.loads(p.read_text()) if p.exists() else {}
    key = f"{season}_n{n}_s{size}"
    if key in cache:
        return cache[key]
    import rasterio

    iid = [i for i in cfg["experiments"]["study"]["season_instances"] if i.startswith(season)][-1]
    codes = [c["code"] for c in cfg["labels"]["classes"]]
    with rasterio.open(resolve(f"data/interim/harmonized_labels/{iid}/labels.tif")) as s:
        lab = s.read(1)
    with rasterio.open(resolve(f"data/processed/spatial_splits/{iid}/split.tif")) as s:
        split = s.read(1)
    H, W = lab.shape
    step = size // 2
    rows = []
    for r in range(8, H - size - 8, step):
        for c in range(8, W - size - 8, step):
            sp = split[r:r + size, c:c + size]
            if not (sp == 2).all():                       # entirely validation
                continue
            lb = lab[r:r + size, c:c + size]
            present = [k for k in codes if (lb == k).sum() > 200]
            crops = sum(k in present for k in (1, 2, 3, 4))
            rows.append((len(present), crops, float(np.isin(lb, codes).mean()), r, c))
    rows.sort(reverse=True)
    out = []
    for n_cls, crops, frac, r, c in rows:                 # non-overlapping, spread out
        if all(abs(r - o["row"]) > 4 * size or abs(c - o["col"]) > 4 * size for o in out):
            out.append({"instance": iid, "row": int(r), "col": int(c), "size": size,
                        "n_classes": int(n_cls), "n_crops": int(crops), "labelled_frac": round(frac, 3)})
        if len(out) == n:
            break
    cache[key] = out
    p.write_text(json.dumps(cache, indent=1))
    return out


def _window_doy_v3(g, w: dict, patches: np.ndarray, T: int, cfg: dict, meta: dict) -> np.ndarray:
    """DoY v3 features for every pixel of a preview window - same inputs as the training samples:
    actual S2 observation days of each pixel, previous season prepended when it is in the cubes."""
    import pandas as pd
    import zarr

    from ..features.phenology_v3 import detect_all, patch_series

    pcfg = cfg["preprocessing"]["phenology"]
    r0, c0, s = w["row"], w["col"], w["size"]
    epoch = pd.Timestamp("1970-01-01")
    cur_start = (pd.Timestamp(g.attrs["season_start"]) - epoch).days
    ob = g["obs_day"][:T, 0, r0:r0 + s, c0:c0 + s].reshape(T, -1).T            # (n, T), pixel order = row-major
    ob = np.where(ob == NODATA, -1, ob)
    n = s * s
    cd, cv = patch_series(patches[:, :, 0], ob, meta["week_offset_days"], np.full(n, cur_start))
    dates, vals = cd, cv
    season, year = w["instance"].split("_")
    prev = {"cool": ("wet", -1), "hot": ("cool", 0), "wet": ("hot", 0)}[season]
    pi = f"{prev[0]}_{int(year) + prev[1]}"
    pz = resolve(f"data/processed/cubes/{pi}.zarr")
    if pcfg.get("use_previous_season", True) and (pz / ".verified").exists():
        gp = zarr.open_group(str(pz), "r")
        Tp = gp["data"].shape[0]
        pb = gp["data"][:, 0, r0 - 4:r0 + s + 4, c0 - 4:c0 + s + 4]
        rr, cc = np.mgrid[0:s, 0:s]
        pp = np.stack([pb[:, r:r + 8, c:c + 8] for r, c in zip(rr.ravel(), cc.ravel())])   # (n, Tp, 8, 8)
        po = gp["obs_day"][:, 0, r0:r0 + s, c0:c0 + s].reshape(Tp, -1).T
        po = np.where(po == NODATA, -1, po)
        pstart = (pd.Timestamp(gp.attrs["season_start"]) - epoch).days
        pd_, pv = patch_series(pp, po, list(gp.attrs["week_offset_days"]), np.full(n, pstart))
        dates, vals = np.concatenate([pd_, cd], 1), np.concatenate([pv, cv], 1)
    s0 = np.full(n, float(cur_start))
    f, _, _, _ = detect_all(dates, vals, s0, s0 + min(7 * T, meta["season_days"]), pcfg, workers=8)
    return f


class PreviewSet:
    """Processed inputs of the preview windows for one (season, T')."""

    def __init__(self, season: str, T: int, stats: dict, cfg: dict, meta: dict):
        import rasterio
        import zarr

        n = cfg["experiments"]["training"].get("preview_windows", 3)
        size = cfg["experiments"]["training"].get("preview_window_px", 128)
        self.windows = choose_windows(season, cfg, n, size)
        self.T, self.size = T, size
        sm = cfg["preprocessing"]["smoothing"]
        mean = np.array(stats["mean"], np.float32)[None, None, :, None, None]
        std = np.array(stats["std"], np.float32)[None, None, :, None, None]
        pos = week_positions(meta["week_offset_days"], meta["season_days"], T)
        self.items = []
        for w in self.windows:
            g = zarr.open_group(str(resolve(f"data/processed/cubes/{w['instance']}.zarr")), "r")
            r0, c0, s = w["row"], w["col"], size
            blk = g["data"][:T, :, r0 - 4:r0 + s + 4, c0 - 4:c0 + s + 4]
            rr, cc = np.mgrid[0:s, 0:s]
            patches = np.stack([blk[:, :, r:r + 8, c:c + 8] for r, c in zip(rr.ravel(), cc.ravel())])
            x = fill_and_smooth(to_physical(patches, list(range(6))), sm)
            doy = _window_doy_v3(g, w, patches, T, cfg, meta)
            ndvi = x[:, T // 2, 0, 4, 4].reshape(s, s)
            x = np.nan_to_num((x - mean) / std, nan=0.0).astype(np.float16)
            with rasterio.open(resolve(f"data/interim/harmonized_labels/{w['instance']}/labels.tif")) as src:
                ref = src.read(1, window=((r0, r0 + s), (c0, c0 + s)))
            self.items.append({"x": x, "doy": doy, "ndvi": ndvi,
                               "ref": ref, "title": f"{w['instance']} val window r{r0} c{c0}"})


def preview_figure(predict_fn, pset: PreviewSet, class_codes, class_names, colors, epoch, title: str):
    """Predict every preview window and draw the comparison figure.

    ``predict_fn(x, doy) -> probs``: x (n, T, 6, 8, 8) standardised fp16, doy (n, 6) values+masks.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    lut = ["#ffffff"] + [colors[n] for n in class_names]
    cmap, norm = ListedColormap(lut), BoundaryNorm(np.arange(len(lut) + 1) - 0.5, len(lut))
    to_idx = {0: 0, **{c: i + 1 for i, c in enumerate(class_codes)}}
    k = len(pset.items)
    fig, axes = plt.subplots(k, 4, figsize=(13, 3.3 * k), squeeze=False)
    for i, it in enumerate(pset.items):
        p = np.concatenate([predict_fn(it["x"][a:a + 4096], it["doy"][a:a + 4096])
                            for a in range(0, len(it["x"]), 4096)])
        s = pset.size
        pred = np.asarray(class_codes)[p.argmax(1)].reshape(s, s)
        ref = np.where(np.isin(it["ref"], class_codes), it["ref"], 0)
        lab = ref > 0
        acc = float((pred[lab] == ref[lab]).mean()) if lab.any() else float("nan")
        axes[i, 0].imshow(it["ndvi"], vmin=0, vmax=0.9, cmap="YlGn"); axes[i, 0].set_title(f"NDVI week {pset.T // 2}", fontsize=8)
        axes[i, 1].imshow(np.vectorize(to_idx.get)(ref), cmap=cmap, norm=norm); axes[i, 1].set_title("reference labels", fontsize=8)
        axes[i, 2].imshow(np.vectorize(to_idx.get)(pred), cmap=cmap, norm=norm)
        axes[i, 2].set_title(f"prediction (acc on labelled px {acc:.2f})", fontsize=8)
        im = axes[i, 3].imshow(p.max(1).reshape(s, s), vmin=0, vmax=1); axes[i, 3].set_title("max probability", fontsize=8)
        axes[i, 0].set_ylabel(it["title"], fontsize=7)
        for ax in axes[i]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes[:, 3], shrink=0.6)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=colors[n]) for n in class_names], labels=class_names,
               ncol=len(class_names), loc="lower center", fontsize=7, frameon=False)
    fig.suptitle(f"{title} - {epoch if isinstance(epoch, str) else f'epoch {epoch}'}", fontsize=10)
    return fig


def confusion_figure(cm: np.ndarray, class_names: list[str], title: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm)
    rn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(class_names)), class_names, fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n{rn[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if rn[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("reference")
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8, label="row-normalised (recall)")
    fig.tight_layout()
    return fig
