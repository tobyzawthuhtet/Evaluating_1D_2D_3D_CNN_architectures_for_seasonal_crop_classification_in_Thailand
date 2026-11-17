#!/usr/bin/env python
"""Stage 12d - accuracy of the whole-basin maps (stage 12c) against the reference labels, per model.

    python scripts/12d_basin_accuracy.py                       # every instance in outputs/basin/
    python scripts/12d_basin_accuracy.py --instances wet_2023

Same rules as the site maps (src/evaluation/region_predict.py): reference = the harmonised 7-class labels of the
season instance (data/interim/harmonized_labels/<instance>/labels.tif, 0 = unlabelled), scored on HELD-OUT pixels
only (partition.tif: val + test blocks; training blocks and the 320 m buffers are excluded), inside the basin (AOI).
Every pixel's prediction is compared with its own label (map vs label; not the patch anchors of stage 11).
Tile by tile (81 tiles of 15 km), so unfinished runs give partial scores (the tile count is reported).
For reference, the same metrics on ALL labelled pixels (incl. training blocks, optimistic) are stored too.

Outputs: outputs/basin/<instance>/accuracy.json   {model: {"heldout": metrics, "all_labelled": metrics, ...}}
         outputs/basin/aoi_mask_s8.npy            basin mask at 1/8 resolution (dashboard clipping)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# rasterio (GDAL) before pyarrow (via pandas): same heap-corruption guard as scripts/03_harmonize_labels.py
import rasterio
import numpy as np
from rasterio.features import geometry_mask
from rasterio.windows import Window

from src.common.config import load_config, resolve
from src.labels.harmonize_classes import class_tables

OUT = "outputs/basin"
MODELS = ["cnn1d", "cnn1d_lstm", "cnn2d", "cnn3d", "cnn3d_doy", "random_forest"]
HELD = (2, 3)                       # partition.tif: 1 train, 2 val, 3 test, 0 buffer / unassigned
MASK_STEP = 8


def _basin():
    spec = importlib.util.spec_from_file_location("p12c", Path(__file__).parent / "12c_predict_basin.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def metrics_from_confusion(cm: np.ndarray, names: list[str]) -> dict:
    """The metrics of src/evaluation/metrics.py computed directly from a confusion matrix (rows = reference,
    columns = prediction), so memory does not grow with the pixel count. Classes absent from the reference get NaN
    recall / F1 and are excluded from the macro averages (same rule as classification_metrics)."""
    cm = cm.astype(np.float64)
    n = cm.sum()
    if not n:
        return {}
    tp, sup, prd = np.diag(cm), cm.sum(1), cm.sum(0)
    present = sup > 0
    p = np.divide(tp, prd, out=np.zeros_like(tp), where=prd > 0)
    r = np.divide(tp, sup, out=np.zeros_like(tp), where=sup > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)
    return {"overall_accuracy": float(tp.sum() / n), "balanced_accuracy": float(r[present].mean()),
            "macro_precision": float(p[present].mean()), "macro_recall": float(r[present].mean()),
            "macro_f1": float(f[present].mean()), "weighted_f1": float(np.average(f, weights=sup)), "n": int(n),
            "per_class": {names[k]: {"precision": float(p[k]), "recall": float(r[k]) if present[k] else float("nan"),
                                     "f1": float(f[k]) if present[k] else float("nan"), "support": int(sup[k])}
                          for k in range(len(names))},
            "confusion_matrix": cm.astype(np.int64).tolist()}


def _read(path: Path, win: Window) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1, window=win, boundless=True, fill_value=0)


def write_aoi_mask(aoi, grid) -> None:
    from rasterio.transform import Affine

    H, W = -(-grid.height // MASK_STEP), -(-grid.width // MASK_STEP)
    inside = ~geometry_mask([aoi], out_shape=(H, W), transform=grid.transform * Affine.scale(MASK_STEP))
    np.save(resolve(f"{OUT}/aoi_mask_s{MASK_STEP}.npy"), inside)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", nargs="+")
    args = ap.parse_args()
    cfg = load_config()
    tab = class_tables(cfg["labels"])
    codes, names = tab.code.tolist(), tab.name.tolist()
    lut = np.full(256, -1, np.int64)
    lut[codes] = np.arange(len(codes))
    tiles, aoi, grid = _basin().basin_tiles(cfg)
    write_aoi_mask(aoi, grid)
    root = resolve(OUT)
    insts = args.instances or sorted(p.name for p in root.iterdir() if (p / "tiles").is_dir())
    part_p = resolve("data/processed/spatial_splits/partition.tif")
    for iid in insts:
        lab_p = resolve(f"data/interim/harmonized_labels/{iid}/labels.tif")
        conf = {m: {"heldout": np.zeros((len(codes), len(codes)), np.int64),
                    "all": np.zeros((len(codes), len(codes)), np.int64), "tiles": 0} for m in MODELS}
        for t in tiles:
            d = root / iid / "tiles" / t["name"]
            have = [m for m in MODELS if (d / f"{m}.tif").exists()]
            if not have:
                continue
            with rasterio.open(d / f"{have[0]}.tif") as src:
                c0 = round((src.transform.c - grid.xmin) / grid.res)
                r0 = round((grid.ymax - src.transform.f) / grid.res)
                win, tr = Window(c0, r0, src.width, src.height), src.transform
            ref = lut[_read(lab_p, win)]
            part = _read(part_p, win)
            inside = ~geometry_mask([aoi], out_shape=ref.shape, transform=tr)
            lab = inside & (ref >= 0)
            held = lab & np.isin(part, HELD)
            for m in have:
                with rasterio.open(d / f"{m}.tif") as src:
                    pred = lut[src.read(1)]
                for key, sel in (("heldout", held & (pred >= 0)), ("all", lab & (pred >= 0))):
                    if sel.any():
                        k = len(codes)
                        conf[m][key] += np.bincount(ref[sel] * k + pred[sel], minlength=k * k).reshape(k, k)
                conf[m]["tiles"] += 1
        out = {}
        for m, c in conf.items():
            if not c["tiles"]:
                continue
            rec = {"tiles": c["tiles"], "tiles_total": len(tiles)}
            for key, name in (("heldout", "heldout"), ("all", "all_labelled")):
                rec[name] = metrics_from_confusion(c[key], names)
            out[m] = rec
            h = rec["heldout"]
            print(f"{iid} {m}: {c['tiles']}/{len(tiles)} tiles, held-out OA {h.get('overall_accuracy', float('nan')):.3f} "
                  f"macro-F1 {h.get('macro_f1', float('nan')):.3f} (n {h.get('n', 0):,})")
        (root / iid / "accuracy.json").write_text(json.dumps({"instance": iid, "classes": names, "models": out,
                                                              "rule": "held-out = val + test partitions, inside the basin, "
                                                                      "labelled pixels; map pixel vs its label"},
                                                             indent=1, default=float))


if __name__ == "__main__":
    main()
