#!/usr/bin/env python
"""Stage 13b - re-apply the class colours of configs/labels.yaml to every map already produced (no re-prediction).

    python scripts/13b_recolor_maps.py                 # site maps + basin maps
    python scripts/13b_recolor_maps.py --only basin

The GeoTIFFs store class codes; only their embedded colour table and the PNG quick-looks derived from them carry
colours. This script rewrites, from the current config:
  outputs/predictions/<instance>/<site>/<key>.tif, reference.tif     colour table (in place)
  outputs/predictions/<instance>/<site>/<key>__{orig,cons}.png, reference.png   EPSG:4326 quick-looks (dashboard)
  outputs/basin/<instance>/<model>.tif (+ tiles/*/<model>.tif)       colour table (in place)
  outputs/basin/<instance>/<model>.png                              basin quick-look
  outputs/basin/<instance>/_dash/                                   dashboard overlay cache (deleted -> rebuilt)
Figures (stages 13, 17) are redrawn by running those scripts afterwards.
"""
from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rasterio  # noqa: F401  (import order: rasterio before pyarrow)
import numpy as np

from src.common.config import load_config, resolve
from src.evaluation.region_predict import _colormap, png_classes, to_wgs84


def recolor_tif(path: Path, cmap: dict) -> None:
    with rasterio.open(path, "r+") as dst:          # GeoTIFF keeps one colour table, on band 1 (as write_tif)
        dst.write_colormap(1, cmap)


def site_maps(cmap: dict, log) -> None:
    root = resolve("outputs/predictions")
    n = 0
    for d in sorted(p for p in root.glob("*/*") if p.is_dir()):
        for tif in sorted(d.glob("*.tif")):
            if tif.name.endswith("_conf.tif") or tif.name in ("valid.tif", "partition.tif"):
                continue
            recolor_tif(tif, cmap)
            with rasterio.open(tif) as src:
                bands, tr, crs = src.read(), src.transform, src.crs
            if tif.stem == "reference":
                a, _ = to_wgs84(bands[0], tr, crs, True, 0)
                png_classes(d / "reference.png", a, cmap)
            else:
                for kind, band in (("orig", 0), ("cons", 1)):
                    if band < len(bands):
                        a, _ = to_wgs84(bands[band], tr, crs, True, 0)
                        png_classes(d / f"{tif.stem}__{kind}.png", a, cmap)
            n += 1
    log(f"site maps: {n} GeoTIFFs recoloured with their PNG quick-looks")


def basin_maps(cfg, cmap: dict, log) -> None:
    root = resolve("outputs/basin")
    if not root.exists():
        return
    spec = importlib.util.spec_from_file_location("p12c", Path(__file__).parent / "12c_predict_basin.py")
    b12c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b12c)
    classes = {c["code"]: c for c in cfg["labels"]["classes"]}
    models = ["cnn1d", "cnn1d_lstm", "cnn2d", "cnn3d", "cnn3d_doy", "random_forest"]
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        nt = 0
        for tif in d.glob("tiles/*/*.tif"):
            if not tif.name.endswith("_pmax.tif"):
                recolor_tif(tif, cmap)
                nt += 1
        nm = 0
        for m in models:
            f = d / f"{m}.tif"
            if f.exists():
                recolor_tif(f, cmap)
                with rasterio.open(f) as src:
                    a = src.read(1)
                b12c._quicklook(a, classes, d / f"{m}.png")
                del a
                nm += 1
        shutil.rmtree(d / "_dash", ignore_errors=True)             # dashboard overlays: rebuilt on demand
        log(f"basin {d.name}: {nt} tile GeoTIFFs, {nm} mosaics (+ quick-looks) recoloured; dashboard cache cleared")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["sites", "basin"])
    args = ap.parse_args()
    cfg = load_config()
    cmap = _colormap(cfg["labels"]["classes"])
    print("colours:", {c["name"]: c["color"] for c in cfg["labels"]["classes"]})
    if args.only in (None, "sites"):
        site_maps(cmap, print)
    if args.only in (None, "basin"):
        basin_maps(cfg, cmap, print)


if __name__ == "__main__":
    main()
