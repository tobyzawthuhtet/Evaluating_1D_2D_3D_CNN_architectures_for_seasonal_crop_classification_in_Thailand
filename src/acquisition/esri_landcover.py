"""Esri | Impact Observatory 10 m Annual LULC (io-lulc-annual-v02) acquisition.

Only the items intersecting the AOI are accessed; data are read window by
window directly from the remote COGs into the common analysis grid with
nearest-neighbour resampling (categorical) and written to a local tiled
GeoTIFF. Output is written to ``*.part`` and renamed when complete, so an
interrupted run restarts cleanly. Provenance is stored alongside.
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from tqdm import tqdm

from ..common.grid import Grid, verify_readable
from .stac_client import open_catalog, signed_href, with_retries


def query_items(cfg_src: dict, bbox_wgs84, year: int):
    cat = open_catalog(cfg_src["stac_api"])
    search = cat.search(collections=[cfg_src["collection"]], bbox=bbox_wgs84,
                        datetime=f"{year}-01-01/{year}-12-31")
    items = [it for it in search.items() if it.properties.get("start_datetime", "")[:4] == str(year)]
    return cat, items


def verify_class_dictionary(cat, cfg_src: dict) -> dict:
    """Compare configured class codes with the collection's published ones."""
    coll = cat.get_collection(cfg_src["collection"])
    published = coll.summaries.to_dict().get("classification:classes") or []
    pub = {int(c["value"] if "value" in c else c["values"][0]): c.get("description") or c.get("summary") for c in published}
    if not pub:
        ia = coll.extra_fields.get("item_assets", {}).get(cfg_src["asset"], {})
        pub = {int(c["values"][0]): c["summary"] for c in ia.get("file:values", [])}
    conf = {int(k): v for k, v in cfg_src["classes"].items()}
    mism = {k: (conf.get(k), pub.get(k)) for k in set(conf) | set(pub)
            if (conf.get(k) or "").lower() != (pub.get(k) or "").lower()}
    return {"published": pub, "configured": conf, "mismatches": mism,
            "license": coll.license, "temporal_extent": [str(t) for t in coll.extent.temporal.intervals[0]]}


def download_year(cfg_src: dict, grid: Grid, bbox_wgs84, year: int, out_path: Path, tile: int = 4096, log=None) -> dict:
    out_path = Path(out_path)
    prov_path = out_path.with_suffix(".provenance.json")
    if out_path.exists() and prov_path.exists():
        if log:
            log.info(f"ESRI {year}: cached -> {out_path}")
        return json.loads(prov_path.read_text())

    cat, items = query_items(cfg_src, bbox_wgs84, year)
    if not items:
        raise FileNotFoundError(f"No {cfg_src['collection']} items for {year} intersecting {bbox_wgs84}")
    classes = verify_class_dictionary(cat, cfg_src)
    if classes["mismatches"]:
        raise ValueError(f"ESRI class dictionary differs from configuration: {classes['mismatches']}")

    hrefs = {it.id: signed_href(it, cfg_src["asset"]) for it in items}

    def resign(k, e):
        if log:
            log.warning(f"ESRI read retry {k + 1}: {e}")
        for it in items:
            hrefs[it.id] = signed_href(it, cfg_src["asset"])

    part = out_path.with_suffix(".part.tif")
    profile = grid.profile("uint8", nodata=cfg_src["nodata"])
    counts = np.zeros(256, dtype=np.int64)
    t0 = time.time()
    with rasterio.open(part, "w", **profile) as dst:
        wins = list(grid.windows(tile))
        for core, _ in tqdm(wins, desc=f"ESRI {year}", unit="tile"):
            out = np.zeros((int(core.height), int(core.width)), dtype=np.uint8)
            wb = grid.window_bounds(core)
            for it in items:
                def read():
                    with rasterio.open(hrefs[it.id]) as src, WarpedVRT(
                        src, crs=grid.rio_crs, transform=grid.transform, width=grid.width, height=grid.height,
                        resampling=Resampling.nearest, nodata=cfg_src["nodata"],
                    ) as vrt:
                        return vrt.read(1, window=core)
                ibbox = it.properties.get("proj:bbox")
                if ibbox and (ibbox[0] > wb[2] or ibbox[2] < wb[0] or ibbox[1] > wb[3] or ibbox[3] < wb[1]):
                    continue
                arr = with_retries(read, on_retry=resign)
                fill = (out == 0) & (arr != 0)
                out[fill] = arr[fill]
            counts += np.bincount(out.ravel(), minlength=256)
            dst.write(out, 1, window=core)
        dst.update_tags(product=cfg_src["product"], collection=cfg_src["collection"], year=str(year))
    nbad = verify_readable(part)
    if nbad:
        raise IOError(f"ESRI {year}: {nbad} unreadable blocks after write - rerun")
    part.rename(out_path)

    prov = {
        "product": cfg_src["product"], "collection": cfg_src["collection"], "stac_api": cfg_src["stac_api"],
        "year": year, "items": [{"id": it.id, "datetime": [it.properties.get("start_datetime"), it.properties.get("end_datetime")],
                                 "proj:code": it.properties.get("proj:code") or it.properties.get("proj:epsg"),
                                 "href": it.assets[cfg_src["asset"]].href.split("?")[0]} for it in items],
        "license": classes["license"], "class_dictionary": classes["published"],
        "collection_temporal_extent": classes["temporal_extent"],
        "grid": {"crs": grid.crs, "res": grid.res, "bounds": grid.bounds, "shape": [grid.height, grid.width]},
        "resampling": "nearest", "pixel_counts": {int(k): int(v) for k, v in enumerate(counts) if v},
        "accessed_utc": datetime.now(timezone.utc).isoformat(), "seconds": round(time.time() - t0, 1),
        "sha256_first_mb": _sha_head(out_path),
    }
    prov_path.write_text(json.dumps(prov, indent=2))
    return prov


def _sha_head(path: Path, nbytes: int = 1 << 20) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read(nbytes)).hexdigest()
