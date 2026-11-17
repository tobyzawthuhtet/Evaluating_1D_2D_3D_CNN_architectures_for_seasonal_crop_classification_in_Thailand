"""Phenological timing features (green-up, NDVI peak, senescence) for 3D CNN + DoY.

Version 2 (2026-10-13). Computed on the 8 x 8 patch-mean NDVI trajectory (less sensitive to a
single noisy pixel than the anchor alone) AFTER truncation to the first T' weeks, gap filling and
zero-phase smoothing - the same order as the model inputs - so early-season runs only use the weeks
they are allowed to see.

Each stage is detected INDEPENDENTLY (version 1 chained green-up and senescence to a strict peak
test, so one failed condition discarded all three - e.g. cool-season cassava/sugarcane, planted in
the previous season, start high and are harvested in the season: no rise -> no peak -> the obvious
senescence was lost). On the smoothed series v(t), t = week index, p = argmax v:

* the season must show a phenological signal: max(v) - min(v) >= ``min_amplitude`` (0.15),
  otherwise every stage is undefined (flat trajectories: built-up, water, evergreen trees);
* peak        = week p; undefined when NDVI is still rising in the last available week
                (p == T'-1 and v[-1] > v[-2]: the true peak lies beyond the observed period);
* green-up    = first week after the pre-peak minimum where v reaches the midpoint between that
                minimum and v[p]; requires a rise >= ``min_change`` (0.1); defined even when the
                peak itself is undefined (crop still greening at the end of the window);
* senescence  = first week after p where v falls to the midpoint between v[p] and the post-peak
                minimum; requires a fall >= ``min_change``; defined even when the peak is the first
                week (crop planted in an earlier season and harvested in this one).
Timing = week-centre day of season / season length (0..1; the cool season crosses New Year, so
calendar DoY would not be monotonic). Undefined stages are -1 (as the brief requires) and get an
explicit 0/1 mask, so the model can tell "not observed" from "early in the season".
"""
from __future__ import annotations

import numpy as np

STAGES = ["greenup", "peak", "senescence"]
DOY_VERSION = 2


def phenology_features(ndvi: np.ndarray, week_pos: np.ndarray, min_amplitude: float = 0.15,
                       min_change: float = 0.1, missing_value: float = -1.0) -> tuple[np.ndarray, np.ndarray]:
    """ndvi (N, T) gap-filled + smoothed; week_pos (T,) week-centre position in season (0..1).

    Returns (values (N, 3), defined_mask (N, 3)) for [green-up, peak, senescence].
    """
    n, T = ndvi.shape
    val = np.full((n, 3), missing_value, np.float32)
    ok = np.zeros((n, 3), bool)
    if T < 3:
        return val, ok.astype(np.float32)
    v_all = np.asarray(ndvi, np.float32)
    good = np.isfinite(v_all).all(1) & ((np.nanmax(v_all, 1) - np.nanmin(v_all, 1)) >= min_amplitude)
    for i in np.flatnonzero(good):
        v = v_all[i]
        p = int(np.argmax(v))
        still_rising = p == T - 1 and v[-1] > v[-2]
        if not still_rising:
            val[i, 1], ok[i, 1] = week_pos[p], True
        # green-up: from the pre-peak minimum up to the peak
        m = int(np.argmin(v[:p + 1]))
        rise = v[p] - v[m]
        if p > m and rise >= min_change:
            g = m + int(np.flatnonzero(v[m:p + 1] >= v[m] + 0.5 * rise)[0])
            val[i, 0], ok[i, 0] = week_pos[g], True
        # senescence: from the peak down to the post-peak minimum
        if p < T - 1:
            fall = v[p] - v[p:].min()
            if fall >= min_change:
                s = p + int(np.flatnonzero(v[p:] <= v[p] - 0.5 * fall)[0])
                val[i, 2], ok[i, 2] = week_pos[s], True
    return val, ok.astype(np.float32)


def patch_mean_ndvi(x_ndvi: np.ndarray) -> np.ndarray:
    """(N, T, 8, 8) gap-filled NDVI -> (N, T) mean over the footprint (never-observed pixels ignored)."""
    with np.errstate(invalid="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(x_ndvi, axis=(2, 3))


def week_positions(week_offset_days: list[int], season_days: int, T_use: int) -> np.ndarray:
    """Week-centre position (0..1) of the first ``T_use`` weeks."""
    off = np.asarray(week_offset_days[:T_use], np.float32)
    width = np.minimum(7.0, season_days - off)          # last bin may be partial
    return ((off + width / 2) / season_days).astype(np.float32)
