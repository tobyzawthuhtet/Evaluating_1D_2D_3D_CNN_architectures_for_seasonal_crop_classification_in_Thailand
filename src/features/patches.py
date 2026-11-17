"""Patch extraction from the season cubes and model-ready sample construction.

Extraction (``extract_patches``) reads the raw int16 cube around each anchor,
grouped by cube chunk so every chunk is read once, and stores
    X    (N, T, 6, 8, 8) int16   raw weekly composites (-32768 = gap)
on disk (``np.memmap``), plus the per-sample missing fraction. Anchors whose
footprint misses more than ``max_missing_fraction`` of the S2 or S1 values are
flagged and dropped by the caller.

``SampleBuilder`` turns raw patches into model inputs, in this order, so that
truncated-season experiments never see later weeks:
    truncate to the first T' weeks -> select feature bands -> scale to physical
    units -> linear gap fill + zero-phase Butterworth (per pixel, along time)
    -> standardise with TRAINING statistics -> reshape for the model:
        pixel   (6', T')            centre pixel  (1D CNN, 1D CNN-LSTM)
        flat    (6' * T',)          centre pixel  (Random Forest)
        patch2d (6' * T', 8, 8)     time folded into channels (2D CNN)
        patch3d (6', T', 8, 8)      (3D CNN, 3D CNN + DoY)
Pixels never observed in the season (all-NaN after filling) are set to 0 after
standardisation (= training mean) and counted.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

from ..common.config import resolve
from .temporal import butterworth, fill_linear

NODATA = -32768
BANDS = ["NDVI", "EVI", "SAVI", "NDWI", "VV", "VH"]
SCALE = np.array([1e4, 1e4, 1e4, 1e4, 100.0, 100.0], np.float32)
LO, HI = 4, 4          # footprint r-4 .. r+3  ->  slice(r-4, r+4)


def open_cube(iid: str):
    return zarr.open_group(str(resolve(f"data/processed/cubes/{iid}.zarr")), mode="r")


def extract_patches(index: pd.DataFrame, iid: str, out_path: str | Path, workers: int = 8,
                    retries: int = 5) -> pd.DataFrame:
    """Write raw patches for ``index`` (rows of one instance) to ``out_path`` (.npy memmap).

    Returns ``index`` with columns ``row_in_array`` and ``missing_s2`` / ``missing_s1``.
    """
    import time

    g = open_cube(iid)
    d = g["data"]
    T, B, H, W = d.shape
    ch = d.chunks[2]
    idx = index.reset_index(drop=True).copy()
    idx["row_in_array"] = np.arange(len(idx))
    X = np.lib.format.open_memmap(str(out_path), mode="w+", dtype=np.int16, shape=(len(idx), T, B, 8, 8))
    miss = np.zeros((len(idx), 2), np.float32)
    idx["_cr"], idx["_cc"] = idx.row // ch, idx.col // ch

    def work(key):
        sub = idx[(idx._cr == key[0]) & (idx._cc == key[1])]
        r0, r1 = int(sub.row.min()) - LO, int(sub.row.max()) + HI
        c0, c1 = int(sub.col.min()) - LO, int(sub.col.max()) + HI
        for k in range(retries):
            try:
                blk = d[:, :, r0:r1, c0:c1]
                break
            except (OSError, RuntimeError):
                if k == retries - 1:
                    raise
                time.sleep(2 * (k + 1))
        for i, r, c in zip(sub.row_in_array.to_numpy(), sub.row.to_numpy(), sub.col.to_numpy()):
            p = blk[:, :, r - LO - r0:r + HI - r0, c - LO - c0:c + HI - c0]
            X[i] = p
            miss[i, 0] = (p[:, :4] == NODATA).mean()
            miss[i, 1] = (p[:, 4:] == NODATA).mean()
        return len(sub)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, list(idx.groupby(["_cr", "_cc"]).groups)))
    X.flush()
    idx["missing_s2"], idx["missing_s1"] = miss[:, 0], miss[:, 1]
    return idx.drop(columns=["_cr", "_cc"])


def to_physical(x: np.ndarray, bands: list[int]) -> np.ndarray:
    """int16 (..., T, B, ...) -> float32 physical units with NaN gaps, bands axis = -3 for patches."""
    x = x.astype(np.float32)
    x[x == NODATA] = np.nan
    shape = [1] * x.ndim
    shape[2] = len(bands)
    return x / SCALE[bands].reshape(shape)


def fill_and_smooth(x: np.ndarray, smoothing: dict | None) -> np.ndarray:
    """x (N, T, B, 8, 8) physical -> gap-filled (+ zero-phase smoothed) along T."""
    n, T, B, h, w = x.shape
    s = np.moveaxis(x, 1, -1).reshape(-1, T)                 # (N*B*h*w, T)
    f, _ = fill_linear(s, causal=False)
    if smoothing and T >= 4:
        ok = np.isfinite(f).all(1)
        if ok.any():
            f[ok] = butterworth(f[ok], smoothing["order"], smoothing["cutoff_cycles_per_step"], causal=False)
    return np.moveaxis(f.reshape(n, B, h, w, T), -1, 1)


class SampleBuilder:
    """Raw patches -> standardised model inputs for one (season, T', feature subset)."""

    def __init__(self, T_use: int, bands: list[str] | None = None, smoothing: dict | None = None):
        self.T = T_use
        self.bands = [BANDS.index(b) for b in (bands or BANDS)]
        self.band_names = [BANDS[b] for b in self.bands]
        self.smoothing = smoothing
        self.mean = self.std = None

    def physical(self, raw: np.ndarray) -> np.ndarray:
        x = raw[:, :self.T][:, :, self.bands]              # truncate first, then select bands
        return fill_and_smooth(to_physical(x, self.bands), self.smoothing)

    def fit(self, raw_train: np.ndarray) -> "SampleBuilder":
        """Per-band mean / std from TRAINING patches only."""
        x = self.physical(raw_train)
        self.mean = np.nanmean(x, axis=(0, 1, 3, 4)).astype(np.float32)
        self.std = (np.nanstd(x, axis=(0, 1, 3, 4)) + 1e-6).astype(np.float32)
        return self

    def transform(self, raw: np.ndarray) -> tuple[np.ndarray, dict]:
        x = self.physical(raw)
        x = (x - self.mean[None, None, :, None, None]) / self.std[None, None, :, None, None]
        n_nan = int(np.isnan(x).sum())
        x = np.nan_to_num(x, nan=0.0).astype(np.float32)
        return x, {"never_observed_values": n_nan}

    @staticmethod
    def shape_for(x: np.ndarray, kind: str) -> np.ndarray:
        """x (N, T, B, 8, 8) standardised -> model input layout."""
        n, T, B = x.shape[:3]
        if kind == "pixel":
            return np.ascontiguousarray(np.moveaxis(x[:, :, :, LO, LO], 1, 2))        # (N, B, T)
        if kind == "flat":
            return np.ascontiguousarray(np.moveaxis(x[:, :, :, LO, LO], 1, 2).reshape(n, B * T))
        if kind == "patch2d":
            return np.ascontiguousarray(np.moveaxis(x, 1, 2).reshape(n, B * T, 8, 8))  # (N, B*T, 8, 8)
        if kind == "patch3d":
            return np.ascontiguousarray(np.moveaxis(x, 1, 2))                          # (N, B, T, 8, 8)
        raise ValueError(kind)
