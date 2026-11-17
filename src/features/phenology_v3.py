"""Phenological stage detection and DoY encoding for the 3D CNN + DoY model - version 3.

Specification (user, 2026-10-13). For each pixel (sample anchor) and season:
1. read the NDVI profile with ACTUAL observation dates - the 8 x 8 patch-mean NDVI of every weekly
   composite, dated by the day the anchor's Sentinel-2 observation was acquired (week centre if the
   anchor itself was cloudy that week but other footprint pixels were not);
   Edge rule (symmetric): a maximum in the last week while NDVI is still rising, or in the first week
   while NDVI is already falling, is not a peak - the true peak lies outside the observed season
   (configs phenology.edge_peak_at_start). Senescence on such a falling limb is still detected.
2. smoothing and noise filtering - an observation deviating from the median of its two neighbours by
   more than ``outlier_ndvi`` is dropped (residual cloud / shadow), the rest is interpolated onto a
   regular ``grid_days`` grid between the first and last observation and smoothed with a zero-phase
   Butterworth filter;
3. stages: green-up = sustained NDVI increase, peak = prominent local NDVI maximum, senescence =
   sustained decline after the peak;
4. configurable amplitude, slope, prominence and minimum-duration thresholds (configs phenology:);
5. partial detection - any combination of the three stages;
6. no continuity (user decision 2026-10-13): only the current season's observations are used
   (configs phenology.use_previous_season: false). A stage not detected within the season - e.g. a
   green-up that happened in the previous season - is unavailable (Sin 0, Bool 0); nothing is taken
   from a previous cycle. (The code can prepend the previous season if that is ever re-enabled.)
7. multiple crop cycles - peaks are separated by troughs (and >= ``min_cycle_separation_weeks``);
   each cycle has its own green-up / peak / senescence; the reported cycle is the one relevant to
   the current season (peak inside the season - the most prominent if several; otherwise the cycle
   overlapping the season most). Stages of different cycles are never combined.
No crop calendar and no estimated dates: a stage is either detected in the observations or unavailable.

Model features (exactly six, per season):
    Sin_DOY_Green, Sin_DOY_Peak, Sin_DOY_Sen, Bool_Green, Bool_Peak, Bool_Sen
    Sin_DOY = sin(2 pi (DOY - 1) / L),  L = 365 or 366 for the calendar year of the date
    Bool = 1 when the stage was detected, else 0 (and Sin_DOY = 0).
Provenance (kept separately, not a model input), per stage:
    0 unavailable, 1 detected in the current season (2 = previous season, only if continuity is enabled).
"""
from __future__ import annotations

import numpy as np
from scipy import signal

NODATA = -32768
FEATURES = ["Sin_DOY_Green", "Sin_DOY_Peak", "Sin_DOY_Sen", "Bool_Green", "Bool_Peak", "Bool_Sen"]
STAGES = ["greenup", "peak", "senescence"]
PROV = {0: "unavailable", 1: "detected_current_season", 2: "detected_previous_season"}
EPOCH = np.datetime64("1970-01-01")


def patch_series(ndvi_patch: np.ndarray, obsday: np.ndarray, week_off: list[int], start: np.ndarray):
    """(N, T, 8, 8) int16 NDVI x1e4, (N, T) obs day-of-season (-1 = none), week offsets, (N,) start day
    -> dates (N, T) absolute days, values (N, T) patch-mean NDVI (NaN = no observation that week)."""
    x = ndvi_patch.astype(np.float32)
    valid = x != NODATA
    cnt = valid.sum((2, 3))
    val = np.where(cnt > 0, np.where(valid, x, 0).sum((2, 3)) / np.maximum(cnt, 1) / 1e4, np.nan)
    wk = np.asarray(week_off, np.float32)[None, : x.shape[1]] + 3.0          # week centre
    day = np.where(obsday >= 0, obsday.astype(np.float32), wk)
    return start[:, None].astype(np.float64) + day, val.astype(np.float32)


def _sustained(ds: np.ndarray, i: int, sign: int, min_slope: float, min_dur: int) -> bool:
    """Run of weekly differences with sign*diff >= min_slope containing step i is >= min_dur long."""
    ok = sign * ds >= min_slope
    if i < 0 or i >= len(ok) or not ok[i]:
        return False
    a = i
    while a > 0 and ok[a - 1]:
        a -= 1
    b = i
    while b < len(ok) - 1 and ok[b + 1]:
        b += 1
    return (b - a + 1) >= min_dur


def detect_one(dates: np.ndarray, values: np.ndarray, season_start: float, season_end: float, cfg: dict):
    """One pixel. Returns (stage_days (3,) absolute days or NaN, provenance (3,) int, n_cycles)."""
    out = np.full(3, np.nan)
    prov = np.zeros(3, np.int8)
    m = np.isfinite(values) & np.isfinite(dates)
    d, v = dates[m], values[m]
    if len(v) < cfg["min_observations"]:
        return out, prov, 0
    o = np.argsort(d)
    d, v = d[o], v[o]
    # noise filter: isolated deviations from the neighbour median (cloud / shadow residuals)
    if len(v) >= 3:
        nb = np.median(np.stack([v[:-2], v[1:-1], v[2:]]), axis=0)
        bad = np.r_[False, np.abs(v[1:-1] - nb) > cfg["outlier_ndvi"], False]
        d, v = d[~bad], v[~bad]
    if len(v) < cfg["min_observations"]:
        return out, prov, 0
    step = cfg["grid_days"]
    grid = np.arange(d[0], d[-1] + 1e-6, step)
    if len(grid) < 4:
        return out, prov, 0
    s = np.interp(grid, d, v)
    sm = cfg["smoothing"]
    b, a = signal.butter(sm["order"], sm["cutoff_cycles_per_step"] / 0.5)
    s = signal.filtfilt(b, a, s, padlen=min(3 * max(len(a), len(b)), len(s) - 1))
    ds = np.diff(s)
    n = len(s)
    # peaks (edges padded with the series minimum so a season-start maximum can be a peak)
    pad = np.r_[s.min(), s, s.min()]
    pk, _ = signal.find_peaks(pad, prominence=cfg["min_prominence"],
                              distance=max(1, int(round(cfg["min_cycle_separation_weeks"] * 7 / step))))
    pk = [p - 1 for p in pk if 1 <= p <= n]
    if pk and pk[-1] == n - 1 and n >= 2 and s[-1] > s[-2]:
        pk = pk[:-1]                                     # still rising at the end: the true peak is later
    if pk and pk[0] == 0 and n >= 2 and s[0] > s[1] and not cfg.get("edge_peak_at_start", False):
        pk = pk[1:]                                      # already falling at the start: the true peak was earlier
        cycles_from_start_decline = True
    else:
        cycles_from_start_decline = False
    cycles = []                                          # (green_idx, peak_idx, sen_idx, left_trough, right_trough)
    bounds = [0] + pk + [n - 1]
    for j, p in enumerate(pk):
        lt = bounds[j] + int(np.argmin(s[bounds[j]:p + 1]))
        rt = p + int(np.argmin(s[p:bounds[j + 2] + 1]))
        g = sen = None
        rise, fall = s[p] - s[lt], s[p] - s[rt]
        if rise >= cfg["min_amplitude"] and p > lt:
            thr = s[lt] + cfg["crossing_fraction"] * rise
            gi = lt + int(np.flatnonzero(s[lt:p + 1] >= thr)[0])
            if _sustained(ds, max(gi - 1, lt), +1, cfg["min_slope_per_week"] * step / 7, cfg["min_duration_weeks"]):
                g = gi
        if fall >= cfg["min_amplitude"] and rt > p:
            thr = s[p] - cfg["crossing_fraction"] * fall
            si = p + int(np.flatnonzero(s[p:rt + 1] <= thr)[0])
            if _sustained(ds, min(si - 1, len(ds) - 1), -1, cfg["min_slope_per_week"] * step / 7, cfg["min_duration_weeks"]):
                sen = si
        cycles.append((g, p, sen, lt, rt))
    # a season that starts on the falling limb (peak before the season): senescence only
    if cycles_from_start_decline:
        end = pk[0] if pk else n - 1
        rt = int(np.argmin(s[:end + 1]))
        fall = s[0] - s[rt]
        if fall >= cfg["min_amplitude"] and rt > 0:
            si = int(np.flatnonzero(s[:rt + 1] <= s[0] - cfg["crossing_fraction"] * fall)[0])
            if _sustained(ds, max(si - 1, 0), -1, cfg["min_slope_per_week"] * step / 7, cfg["min_duration_weeks"]):
                cycles.insert(0, (None, None, si, 0, rt))
    # a cycle still greening at the end (no peak yet)
    last = pk[-1] if pk else 0
    lt = last + int(np.argmin(s[last:]))
    if lt < n - 1 and s[-1] - s[lt] >= cfg["min_amplitude"]:
        thr = s[lt] + cfg["crossing_fraction"] * (s[-1] - s[lt])
        gi = lt + int(np.flatnonzero(s[lt:] >= thr)[0])
        if _sustained(ds, max(gi - 1, lt), +1, cfg["min_slope_per_week"] * step / 7, cfg["min_duration_weeks"]):
            cycles.append((gi, None, None, lt, n - 1))
    if not cycles:
        return out, prov, 0
    # choose the cycle relevant to the current season
    in_season = lambda i: i is not None and season_start <= grid[i] < season_end
    with_peak_in = [c for c in cycles if c[1] is not None and in_season(c[1])]
    if with_peak_in:
        best = max(with_peak_in, key=lambda c: s[c[1]] - min(s[c[3]], s[c[4]]))
    else:
        def overlap(c):
            lo = grid[c[0] if c[0] is not None else c[3]]
            hi = grid[c[2] if c[2] is not None else c[4]]
            return max(0.0, min(hi, season_end) - max(lo, season_start))
        best = max(cycles, key=overlap)
        if overlap(best) <= 0:
            return out, prov, len(cycles)
    for k, i in enumerate(best[:3]):
        if i is not None and grid[i] < season_end:
            out[k] = grid[i]
            prov[k] = 1 if grid[i] >= season_start else 2
    return out, prov, len(cycles)


def encode(stage_days: np.ndarray) -> np.ndarray:
    """(N, 3) absolute days (NaN = unavailable) -> (N, 6) [Sin_DOY_Green, _Peak, _Sen, Bool_Green, _Peak, _Sen]."""
    ok = np.isfinite(stage_days)
    sinv = np.zeros(stage_days.shape, np.float32)
    if ok.any():
        dt = EPOCH + np.floor(stage_days[ok]).astype("timedelta64[D]")
        year = dt.astype("datetime64[Y]")
        doy = (dt - year).astype(int) + 1
        y = year.astype(int) + 1970
        L = np.where((y % 4 == 0) & ((y % 100 != 0) | (y % 400 == 0)), 366, 365)
        sinv[ok] = np.sin(2 * np.pi * (doy - 1) / L)
    return np.concatenate([sinv, ok.astype(np.float32)], axis=1)


def _detect_chunk(args):
    dates, values, s0, s1, cfg = args
    days = np.full((len(values), 3), np.nan)
    prov = np.zeros((len(values), 3), np.int8)
    ncy = np.zeros(len(values), np.int16)
    for i in range(len(values)):
        days[i], prov[i], ncy[i] = detect_one(dates[i], values[i], s0[i], s1[i], cfg)
    return days, prov, ncy


def detect_all(dates, values, season_start, season_end, cfg, workers: int = 16, chunk: int = 4000):
    """Vector of pixels -> (features (N, 6) float32, provenance (N, 3) int8, n_cycles (N,))."""
    from concurrent.futures import ProcessPoolExecutor

    jobs = [(dates[a:a + chunk], values[a:a + chunk], season_start[a:a + chunk], season_end[a:a + chunk], cfg)
            for a in range(0, len(values), chunk)]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_detect_chunk, jobs))
    days = np.concatenate([r[0] for r in res])
    return encode(days), np.concatenate([r[1] for r in res]), np.concatenate([r[2] for r in res]), days
