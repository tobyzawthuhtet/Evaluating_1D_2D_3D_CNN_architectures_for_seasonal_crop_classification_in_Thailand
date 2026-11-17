"""Temporal gap filling and smoothing of weekly series (applied at sample /
inference time, so every experiment can truncate the season first and never
sees observations after its cut-off week).

Series layout: (..., T) float arrays with NaN for missing weeks.
* ``fill_linear``: linear interpolation between valid weeks; leading gaps take
  the first valid value, trailing gaps the last one (no extrapolation trend).
  ``causal=True`` uses only past observations (forward fill), for the
  early-season mode.
* ``butterworth``: low-pass filter along time; causal one-pass ``lfilter``
  (initialised at the first value) or zero-phase ``filtfilt``.
"""
from __future__ import annotations

import numpy as np
from scipy import signal


def fill_linear(x: np.ndarray, causal: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return (filled, n_valid). All-NaN series are returned as all-NaN."""
    x = np.asarray(x, np.float32)
    shp = x.shape
    T = shp[-1]
    flat = x.reshape(-1, T).copy()
    valid = np.isfinite(flat)
    n_valid = valid.sum(1)
    t = np.arange(T)
    # index of last valid at/before t and first valid at/after t
    prev = np.where(valid, t, -1)
    prev = np.maximum.accumulate(prev, axis=1)
    nxt = np.where(valid, t, T)
    nxt = np.minimum.accumulate(nxt[:, ::-1], axis=1)[:, ::-1]
    rows = np.arange(flat.shape[0])[:, None]
    has_prev, has_next = prev >= 0, nxt < T
    vp = flat[rows, np.clip(prev, 0, T - 1)]
    vn = flat[rows, np.clip(nxt, 0, T - 1)]
    if causal:
        out = np.where(has_prev, vp, np.where(has_next, vn, np.nan))
    else:
        span = np.maximum(nxt - prev, 1)
        w = (t - prev) / span
        interp = vp + (vn - vp) * w
        out = np.where(has_prev & has_next, interp, np.where(has_prev, vp, np.where(has_next, vn, np.nan)))
    out[valid] = flat[valid]
    return out.reshape(shp).astype(np.float32), n_valid.reshape(shp[:-1])


def butterworth(x: np.ndarray, order: int = 2, cutoff: float = 0.25, causal: bool = True) -> np.ndarray:
    """Low-pass along the last axis. ``cutoff`` in cycles/step (Nyquist 0.5)."""
    b, a = signal.butter(order, cutoff / 0.5)
    x = np.asarray(x, np.float32)
    if x.shape[-1] < 2:
        return x
    if causal:
        zi = signal.lfilter_zi(b, a)
        y, _ = signal.lfilter(b, a, x, axis=-1, zi=zi * x[..., :1])
        return y.astype(np.float32)
    padlen = min(3 * max(len(a), len(b)), x.shape[-1] - 1)
    return signal.filtfilt(b, a, x, axis=-1, padlen=padlen).astype(np.float32)


def preprocess_series(x: np.ndarray, cfg_pre: dict, causal: bool | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Gap fill + smooth with the settings in ``configs/preprocessing.yaml``."""
    sm = cfg_pre["smoothing"]
    causal = (sm.get("mode", "causal") == "causal") if causal is None else causal
    filled, n = fill_linear(x, causal=causal)
    ok = np.isfinite(filled).all(-1)
    out = filled.copy()
    if ok.any():
        out[ok] = butterworth(filled[ok], sm["order"], sm["cutoff_cycles_per_step"], causal)
    return out, n
