"""Weekly "last valid observation" composites on the common 10 m grid.

For every 7-day bin, scenes are applied in acquisition order and each valid
pixel overwrites the composite, so a pixel ends up with its LAST valid
(cloud-free / in-swath) observation of the week. A per-pixel ``obs_day``
layer (days since the week start) records which date was used.

Sentinel-2 (L2A SAFE, UTM 47N, grid-aligned):
  * DN 0 = fill; baseline >= N0400 reflectance = (DN - 1000) / 10000.
  * 20 m bands (B8A, B11) are bilinearly upsampled, SCL nearest.
  * invalid: SCL in ``scl_mask_classes``; cloud / shadow / cirrus classes
    dilated by ``scl_dilation_px``; any index non-finite or out of range.
  * indices NDVI, EVI, SAVI, NDWI (Gao: B8A, B11), stored as int16 x 10000.

Sentinel-1 (FastSAR GeoTIFF, EPSG:4326, band 1 = VH, band 2 = VV, linear):
  * warped to the grid with bilinear resampling IN LINEAR POWER, source
    nodata 0 excluded from the kernel; values <= ``db_floor_linear`` invalid.
  * converted to dB AFTER compositing; stored as int16 dB x 100.

Scenes are processed in row strips so worker memory stays ~3 GB.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import reproject
from rasterio.windows import Window
from scipy import ndimage

from ..common.grid import Grid

NODATA = -32768
S2_SCALE = 10000.0
S1_SCALE = 100.0
S2_BANDS = ["NDVI", "EVI", "SAVI", "NDWI"]
S1_BANDS = ["VV", "VH"]
CLOUDY_SCL = (3, 8, 9, 10)          # shadow, cloud medium/high, cirrus -> dilated
STRIP = 1024


def _band_path(safe: str, band: str, res: int) -> str:
    p = glob.glob(f"{safe}/GRANULE/*/IMG_DATA/R{res}m/*_{band}_{res}m.jp2")
    if not p:
        raise FileNotFoundError(f"{band} {res}m missing in {safe}")
    return p[0]


def _grid_overlap(grid: Grid, bounds) -> tuple[int, int, int, int] | None:
    """Grid (row0, row1, col0, col1) covered by ``bounds`` (snapped inward)."""
    gx0, gy0, gx1, gy1 = grid.bounds
    x0, y0, x1, y1 = max(bounds[0], gx0), max(bounds[1], gy0), min(bounds[2], gx1), min(bounds[3], gy1)
    if x0 >= x1 or y0 >= y1:
        return None
    c0 = int(np.ceil((x0 - gx0) / grid.res - 1e-6))
    c1 = int(np.floor((x1 - gx0) / grid.res + 1e-6))
    r0 = int(np.ceil((gy1 - y1) / grid.res - 1e-6))
    r1 = int(np.floor((gy1 - y0) / grid.res + 1e-6))
    return (r0, r1, c0, c1) if r1 > r0 and c1 > c0 else None


class Composite:
    """Full-grid int16 composite with last-valid overwrite semantics."""

    def __init__(self, grid: Grid, n_bands: int, extra: int = 1):
        self.grid = grid
        self.data = np.full((n_bands + extra, grid.height, grid.width), NODATA, np.int16)
        self.n_bands = n_bands

    def put(self, r0: int, c0: int, values: np.ndarray, valid: np.ndarray, extra: list[int]) -> int:
        h, w = valid.shape
        sl = (slice(r0, r0 + h), slice(c0, c0 + w))
        for b in range(self.n_bands):
            np.copyto(self.data[b][sl], values[b], where=valid)
        for k, v in enumerate(extra):
            np.copyto(self.data[self.n_bands + k][sl], np.int16(v), where=valid)
        return int(valid.sum())


# --------------------------------------------------------------------------- S2
def s2_indices(blue, red, nir, nir8a, swir, evi_range=(-1.0, 1.0)):
    """Spectral indices from reflectance arrays (float32). Returns (stack, valid)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (nir - red) / (nir + red)
        evi = 2.5 * (nir - red) / (nir + 6.0 * red - 7.5 * blue + 1.0)
        savi = 1.5 * (nir - red) / (nir + red + 0.5)
        ndwi = (nir8a - swir) / (nir8a + swir)
    st = np.stack([ndvi, evi, savi, ndwi])
    valid = np.isfinite(st).all(0)
    valid &= (np.abs(ndvi) <= 1) & (np.abs(ndwi) <= 1) & (np.abs(savi) <= 1.5)
    valid &= (evi >= evi_range[0]) & (evi <= evi_range[1])
    return st, valid


def s2_scene_into(comp: Composite, scene: pd.Series, week_start: pd.Timestamp, opt: dict,
                  offset_cutover: int = 400, offset: float = -1000.0) -> dict:
    """Apply one S2 L2A product to the composite. Returns per-scene stats."""
    grid = comp.grid
    safe = scene["path"]
    ov = _grid_overlap(grid, (scene.tx0, scene.ty0, scene.tx1, scene.ty1))
    stats = {"path": safe, "n_valid": 0, "n_px": 0}
    if ov is None:
        return stats
    r0, r1, c0, c1 = ov
    # tile pixel offsets of the grid overlap (tiles and grid share 10 m alignment)
    tc0 = int(round((grid.xmin + c0 * grid.res - scene.tx0) / 10.0))
    tr0 = int(round((scene.ty1 - (grid.ymax - r0 * grid.res)) / 10.0))
    add = offset if int(scene["baseline"]) >= offset_cutover else 0.0
    dil = int(opt.get("scl_dilation_px", 0))
    mask_cls = np.array(opt["scl_mask_classes"])
    evi_range = tuple(opt.get("evi_valid_range", (-1.0, 1.0)))
    day = int((scene["sensing_time"].floor("D") - week_start).days)
    halo = dil + 1
    p10 = {b: _band_path(safe, b, 10) for b in ("B02", "B04", "B08")}
    p20 = {b: _band_path(safe, b, 20) for b in ("B8A", "B11", "SCL")}
    H, W = r1 - r0, c1 - c0
    # Read every band ONCE over the overlap (+halo); JP2 strip reads re-decode the codestream.
    a0, a1 = max(0, tr0 - halo), min(10980, tr0 + H + halo)
    w10 = Window(tc0, a0, W, a1 - a0)
    dn = {}
    for b, p in p10.items():
        with rasterio.open(p) as src:
            dn[b] = src.read(1, window=w10)
            t10 = src.transform
    r20a, r20b = max(0, a0 // 2 - 2), min(5490, (a1 + 1) // 2 + 2)
    c20a, c20b = max(0, tc0 // 2 - 2), min(5490, (tc0 + W + 1) // 2 + 2)
    w20 = Window(c20a, r20a, c20b - c20a, r20b - r20a)
    raw20 = {}
    for b, p in p20.items():
        with rasterio.open(p) as src:
            raw20[b] = src.read(1, window=w20)
            t20, crs = src.transform, src.crs
    src_tr = rasterio.windows.transform(w20, t20)
    for s0 in range(0, H, STRIP):
        s1 = min(H, s0 + STRIP)
        # strip (+halo for SCL dilation) in rows of the in-memory 10 m block
        b0 = max(0, tr0 + s0 - halo) - a0
        b1 = min(10980, tr0 + s1 + halo) - a0
        d = {b: v[b0:b1].astype(np.float32) for b, v in dn.items()}
        fill = (d["B02"] == 0) | (d["B04"] == 0) | (d["B08"] == 0)
        dst_tr = rasterio.windows.transform(Window(tc0, a0 + b0, W, b1 - b0), t10)
        up = {}
        for b in ("B8A", "B11", "SCL"):
            out = np.zeros((b1 - b0, W), np.float32 if b != "SCL" else np.uint8)
            reproject(raw20[b].astype(np.float32) if b != "SCL" else raw20[b], out, src_transform=src_tr,
                      src_crs=crs, dst_transform=dst_tr, dst_crs=crs, src_nodata=0, dst_nodata=0,
                      resampling=Resampling.nearest if b == "SCL" else Resampling.bilinear, num_threads=1)
            up[b] = out
        fill |= (up["B8A"] == 0) | (up["B11"] == 0)
        scl = up["SCL"]
        bad = np.isin(scl, mask_cls) | fill
        if dil > 0:
            bad |= ndimage.binary_dilation(np.isin(scl, CLOUDY_SCL), iterations=dil)
        refl = {b: (v + add) / S2_SCALE for b, v in {**d, "B8A": up["B8A"], "B11": up["B11"]}.items()}
        st, ok = s2_indices(refl["B02"], refl["B04"], refl["B08"], refl["B8A"], refl["B11"], evi_range)
        ok &= ~bad
        k0 = (tr0 + s0) - (a0 + b0)          # crop halo back to the strip core
        k1 = k0 + (s1 - s0)
        ok, st = ok[k0:k1], st[:, k0:k1]
        vals = np.round(np.clip(np.nan_to_num(st), -3, 3) * S2_SCALE).astype(np.int16)
        stats["n_valid"] += comp.put(r0 + s0, c0, vals, ok, [day])
        stats["n_px"] += ok.size
    return stats


# --------------------------------------------------------------------------- S1
def s1_scene_into(comp: Composite, scene: pd.Series, week_start: pd.Timestamp, sar: dict, src_cfg: dict) -> dict:
    """Apply one S1 FastSAR slice (linear sigma0) to a LINEAR float composite."""
    grid = comp.grid
    stats = {"path": scene["path"], "n_valid": 0, "n_px": 0}
    from rasterio.warp import transform_bounds

    gb = transform_bounds("EPSG:4326", grid.rio_crs, scene.w, scene.s, scene.e, scene.n, densify_pts=51)
    ov = _grid_overlap(grid, gb)
    if ov is None:
        return stats
    r0, r1, c0, c1 = ov
    order = src_cfg.get("band_order", ["VH", "VV"])
    idx = [order.index(b) + 1 for b in S1_BANDS]           # file band index for VV, VH
    floor = float(src_cfg.get("db_floor_linear", 1e-5))
    day = int((scene["sensing_time"].floor("D") - week_start).days)
    pas = {"ASC": 1, "DESC": 2}.get(scene["pass"], 0)
    sub = Grid(grid.crs, grid.res, grid.xmin + c0 * grid.res, grid.ymax - r0 * grid.res, c1 - c0, r1 - r0)
    with rasterio.open(scene["path"]) as src:
        with WarpedVRT(src, crs=grid.rio_crs, transform=sub.transform, width=sub.width, height=sub.height,
                       resampling=Resampling[sar.get("resampling", "bilinear")], src_nodata=0, nodata=0,
                       dtype="float32", warp_mem_limit=512) as vrt:
            for s0 in range(0, sub.height, STRIP):
                s1 = min(sub.height, s0 + STRIP)
                a = vrt.read(idx, window=Window(0, s0, sub.width, s1 - s0))
                ok = np.isfinite(a).all(0) & (a > floor).all(0)
                stats["n_valid"] += comp.put(r0 + s0, c0, a, ok, [day, pas])
                stats["n_px"] += ok.size
    return stats


class LinearComposite(Composite):
    """S1 composite kept in float32 linear power until the final dB conversion."""

    def __init__(self, grid: Grid, n_bands: int = 2, extra: int = 2):
        self.grid = grid
        self.n_bands = n_bands
        self.lin = np.zeros((n_bands, grid.height, grid.width), np.float32)
        self.extra = np.full((extra, grid.height, grid.width), NODATA, np.int16)

    def put(self, r0, c0, values, valid, extra):
        h, w = valid.shape
        sl = (slice(r0, r0 + h), slice(c0, c0 + w))
        for b in range(self.n_bands):
            np.copyto(self.lin[b][sl], values[b], where=valid)
        for k, v in enumerate(extra):
            np.copyto(self.extra[k][sl], np.int16(v), where=valid)
        return int(valid.sum())

    def to_int16_db(self) -> np.ndarray:
        out = np.full((self.n_bands + self.extra.shape[0],) + self.lin.shape[1:], NODATA, np.int16)
        for b in range(self.n_bands):
            m = self.lin[b] > 0
            out[b][m] = np.round(10.0 * np.log10(self.lin[b][m]) * S1_SCALE).astype(np.int16)
        out[self.n_bands:] = self.extra
        return out


def write_composite(path, grid: Grid, data: np.ndarray, descriptions: list[str], tags: dict,
                    attempts: int = 3, local_tmp: str | None = None) -> None:
    """Write a GeoTIFF safely onto the NAS.

    GDAL writes a GeoTIFF with many in-place updates; on the NFS mounts this has
    twice produced blocks with bad deflate checksums. So the file is written and
    verified on LOCAL disk, then copied to ``<path>.part.tif``, verified again
    (every block decoded) and renamed. A failed check retries the copy (or the
    local write) up to ``attempts`` times before raising.
    """
    import shutil
    import tempfile

    from ..common.grid import verify_readable

    import socket

    # per-process temporary name: two machines finishing the same week never share a file
    part = str(path).replace(".tif", f".{socket.gethostname()}.{os.getpid()}.part.tif")
    prof = grid.profile("int16", count=data.shape[0], nodata=NODATA, predictor=2)
    tmpdir = tempfile.mkdtemp(prefix="scc_", dir=local_tmp or os.environ.get("SCC_LOCAL_TMP"))
    local = os.path.join(tmpdir, os.path.basename(str(path)))
    errors = []
    try:
        for attempt in range(1, attempts + 1):
            if not os.path.exists(local):
                with rasterio.open(local, "w", **prof) as dst:
                    dst.write(data)
                    for i, d in enumerate(descriptions, 1):
                        dst.set_band_description(i, d)
                    dst.update_tags(**{k: str(v) for k, v in tags.items()})
                bad = verify_readable(local)
                if bad:
                    errors.append(f"attempt {attempt}: {bad} bad blocks in local file")
                    os.remove(local)
                    continue
            shutil.copyfile(local, part)
            bad = verify_readable(part)
            if bad:
                errors.append(f"attempt {attempt}: {bad} bad blocks after copy to NAS")
                os.remove(part)
                continue
            os.replace(part, path)
            return
        raise IOError(f"could not write a readable {path}: " + "; ".join(errors))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
