"""Seasonal time-series EDA: pixel sampling from the datacubes, gap-filling
checks, per-class median profiles and the 3 x 6 seasonal profile figure.

Sampling rules (descriptive EDA only, so the held-out data stay untouched):
* TRAINING partition pixels only (split.tif == 1);
* label_confidence >= ``min_confidence`` (default 70: parcel interiors and ESRI
  interiors; parcel boundary pixels, confidence 50, are left out);
* only 5 km blocks whose cube content has been verified against the weekly
  composites (``.verified`` marker, or per-block events of the verify run);
* per class: up to ``n_chunks`` random 250 x 250 cube chunks containing the
  class, ``px_per_chunk`` random pixels in each (spreads samples over space).

Values are the RAW weekly last-valid composites (NaN = no valid observation
that week). Gap filling / smoothing (src/features/temporal.py) is applied to a
copy, so both versions are available.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import zarr

from ..common.config import resolve
from ..common.progress import latest_unit_status

NODATA = -32768
BANDS = ["NDVI", "EVI", "SAVI", "NDWI", "VV", "VH"]
SENSOR_OF_BAND = {"NDVI": 0, "EVI": 0, "SAVI": 0, "NDWI": 0, "VV": 1, "VH": 1}   # obs_day index
# EDA class set (label code -> display name); names follow the requested figure legend
# 7-class schema names and the final project palette (configs/labels.yaml, 2026-10-26)
EDA_CLASSES = {1: "Cassava", 2: "Corn", 3: "Paddy", 4: "Sugarcane", 5: "Water", 6: "Trees", 11: "Built Area"}
CLASS_COLORS = {"Cassava": "#DEAB42", "Corn": "#F28E2B", "Paddy": "#B035AC", "Sugarcane": "#00A2FF",
                "Water": "#1F3A93", "Trees": "#529B3D", "Built Area": "#CC3A32"}
CLASS_SOURCE = {"Cassava": "OAE parcels", "Corn": "OAE parcels", "Paddy": "OAE parcels",
                "Sugarcane": "OAE parcels", "Water": "ESRI Water", "Trees": "ESRI Trees", "Built Area": "ESRI Built area"}


def verified_blocks(iid: str, cube_root: str | Path = "data/processed/cubes",
                    events_dir: str | Path = "outputs/progress/events/seasonal_cubes_verify") -> set | None:
    """None = whole cube verified; otherwise the set of verified block ids."""
    z = resolve(cube_root) / f"{iid}.zarr"
    if (z / ".verified").exists():
        return None
    ev = latest_unit_status(resolve(events_dir))
    return {u.split("/")[1] for u, r in ev.items() if u.startswith(iid + "/") and r["status"] == "done"}


def sample_instance(iid: str, n_chunks: int = 200, px_per_chunk: int = 25, min_confidence: int = 70,
                    seed: int = 42, block_px: int = 500, workers: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    lab_dir = resolve(f"data/interim/harmonized_labels/{iid}")
    with rasterio.open(lab_dir / "labels.tif") as s:
        lab = s.read(1)
    with rasterio.open(lab_dir / "label_confidence.tif") as s:
        conf = s.read(1)
    with rasterio.open(resolve(f"data/processed/spatial_splits/{iid}/split.tif")) as s:
        split = s.read(1)
    ok = (split == 1) & (conf >= min_confidence)
    del conf, split
    g = zarr.open_group(str(resolve(f"data/processed/cubes/{iid}.zarr")), mode="r")
    ch = g["data"].chunks[2]
    vb = verified_blocks(iid)
    picks = []   # (code, r, c)
    for code in EDA_CLASSES:
        rr, cc = np.nonzero((lab == code) & ok)
        if rr.size == 0:
            continue
        if vb is not None:
            bid = np.char.add(np.char.add("b", np.char.zfill((rr // block_px).astype(str), 3)),
                              np.char.add("_", np.char.zfill((cc // block_px).astype(str), 3)))
            keep = np.isin(bid, list(vb))
            rr, cc = rr[keep], cc[keep]
            if rr.size == 0:
                continue
        cid = (rr // ch) * 10_000 + (cc // ch)
        uniq, inv = np.unique(cid, return_inverse=True)
        chosen = rng.choice(uniq.size, size=min(n_chunks, uniq.size), replace=False)
        for k in chosen:
            idx = np.flatnonzero(inv == k)
            sel = rng.choice(idx, size=min(px_per_chunk, idx.size), replace=False)
            picks += [(code, int(rr[i]), int(cc[i])) for i in sel]
    del lab, ok
    pk = pd.DataFrame(picks, columns=["code", "row", "col"])
    pk["chunk"] = list(zip(pk.row // ch, pk.col // ch))

    def read_chunk(key):
        cr, cc_ = key
        sub = pk[pk.chunk == key]
        r0, c0 = cr * ch, cc_ * ch
        for k in range(5):            # transient NAS read errors
            try:
                d = g["data"][:, :, r0:r0 + ch, c0:c0 + ch]
                o = g["obs_day"][:, :, r0:r0 + ch, c0:c0 + ch]
                break
            except (OSError, RuntimeError):
                if k == 4:
                    raise
                import time
                time.sleep(2 * (k + 1))
        rr_, cc2 = sub.row.to_numpy() - r0, sub.col.to_numpy() - c0
        return sub.index.to_numpy(), d[:, :, rr_, cc2], o[:, :, rr_, cc2]

    T = g["data"].shape[0]
    vals = np.full((len(pk), T, 6), np.nan, np.float32)
    obs = np.full((len(pk), T, 2), np.nan, np.float32)
    scale = np.array(g.attrs["scale"], np.float32)
    with ThreadPoolExecutor(workers) as ex:
        for idx, d, o in ex.map(read_chunk, pk.chunk.unique()):
            d = d.astype(np.float32)            # (T, 6, n)
            d[d == NODATA] = np.nan
            vals[idx] = np.moveaxis(d / scale[None, :, None], 2, 0)
            o = o.astype(np.float32)
            o[o == NODATA] = np.nan
            obs[idx] = np.moveaxis(o, 2, 0)
    pk = pk.drop(columns="chunk")
    pk["instance"] = iid
    pk["class"] = pk.code.map(EDA_CLASSES)
    return pk, vals, obs, dict(g.attrs)


def gap_fill_check(vals: np.ndarray, cfg_pre: dict, causal: bool = False) -> tuple[np.ndarray, dict]:
    """Apply the project gap filling + Butterworth smoothing and report what it did.

    ``causal=False`` (default here): linear interpolation + zero-phase filtfilt on
    the full season; ``True``: forward fill + one-pass lfilter (phase lag).
    """
    from ..features.temporal import fill_linear, preprocess_series

    x = np.moveaxis(vals, 1, 2)                  # (n, 6, T)
    filled, n_valid = preprocess_series(x, cfg_pre, causal=causal)
    raw_obs = np.isfinite(x)
    lin, _ = fill_linear(x, causal=causal)
    rep = {
        "mode": "causal" if causal else "zero_phase",
        "missing_frac_raw": float((~raw_obs).mean()),
        "missing_frac_after_fill": float(np.isnan(lin).mean()),
        "series_all_missing_frac": float((n_valid == 0).mean()),
        "observed_values_unchanged_by_fill": bool(np.array_equal(lin[raw_obs], x[raw_obs])),
        "mean_abs_change_by_smoothing": float(np.nanmean(np.abs(filled - lin))),
    }
    return np.moveaxis(filled, 2, 1), rep


def median_profiles(meta: pd.DataFrame, vals: np.ndarray, obs: np.ndarray, attrs: dict,
                    min_valid: int = 30, min_frac: float = 0.05) -> pd.DataFrame:
    """Median per class x week x band; x position = median actual observation date."""
    start = pd.Timestamp(attrs["season_start"])
    rows = []
    for cls, idx in meta.groupby("class").indices.items():
        v, o = vals[idx], obs[idx]
        for t in range(v.shape[1]):
            for b, band in enumerate(BANDS):
                x = v[:, t, b]
                ok = np.isfinite(x)
                n_ok = int(ok.sum())
                od = o[:, t, SENSOR_OF_BAND[band]][ok]
                enough = n_ok >= min_valid and n_ok >= min_frac * len(x)
                rows.append({
                    "instance": attrs["instance"], "class": cls, "week": t, "band": band,
                    "week_start": attrs["week_start"][t],
                    "date": (start + pd.Timedelta(days=float(np.median(od)))) if n_ok else pd.NaT,
                    "median": float(np.median(x[ok])) if enough else np.nan,
                    "q25": float(np.percentile(x[ok], 25)) if enough else np.nan,
                    "q75": float(np.percentile(x[ok], 75)) if enough else np.nan,
                    "n_valid": n_ok, "n_px": len(x), "valid_frac": n_ok / len(x) if len(x) else np.nan,
                })
    return pd.DataFrame(rows)


def median_profiles_filled(meta: pd.DataFrame, filled: np.ndarray, attrs: dict) -> pd.DataFrame:
    """Median of gap-filled + smoothed series; x position = week centre date."""
    start = pd.Timestamp(attrs["season_start"])
    end = pd.Timestamp(attrs["season_end"])
    rows = []
    for cls, idx in meta.groupby("class").indices.items():
        f = filled[idx]
        for t, ws in enumerate(attrs["week_start"]):
            a = pd.Timestamp(ws)
            b = min(a + pd.Timedelta(days=7), end)
            for k, band in enumerate(BANDS):
                x = f[:, t, k]
                ok = np.isfinite(x)
                rows.append({"instance": attrs["instance"], "class": cls, "week": t, "band": band,
                             "week_start": ws, "date": a + (b - a) / 2,
                             "median": float(np.median(x[ok])) if ok.any() else np.nan,
                             "q25": float(np.percentile(x[ok], 25)) if ok.any() else np.nan,
                             "q75": float(np.percentile(x[ok], 75)) if ok.any() else np.nan,
                             "n_valid": int(ok.sum()), "n_px": len(x)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figure
ROW_PAIRS = [("NDVI", "EVI"), ("SAVI", "NDWI"), ("VV", "VH")]
SEASON_TITLES = {"cool": "Cool", "hot": "Hot", "wet": "Wet"}
BAND_LABEL = {"NDVI": "NDVI", "EVI": "EVI", "SAVI": "SAVI", "NDWI": "NDWI", "VV": "VV (dB)", "VH": "VH (dB)"}


def y_limits(prof: pd.DataFrame, pad: float = 0.05) -> dict:
    """Index-specific y ranges from the plotted data (consistent across seasons).

    NDVI, EVI and SAVI share one range; NDWI, VV and VH each get their own.
    Limits cover every plotted median (and IQR band if present) - nothing is clipped.
    """
    def rng(bands, pad_abs):
        d = prof[prof.band.isin(bands)]
        lo = np.nanmin(d[["median", "q25"]].to_numpy()) if "q25" in d else np.nanmin(d["median"])
        hi = np.nanmax(d[["median", "q75"]].to_numpy()) if "q75" in d else np.nanmax(d["median"])
        return (lo - pad_abs, hi + pad_abs)
    vi = rng(["NDVI", "EVI", "SAVI"], pad)
    out = {b: vi for b in ("NDVI", "EVI", "SAVI")}
    out["NDWI"] = rng(["NDWI"], pad)
    out["VV"] = rng(["VV"], 1.0)
    out["VH"] = rng(["VH"], 1.0)
    return out


def plot_seasonal_profiles(prof: pd.DataFrame, instances: list[str], out_path, title: str,
                           classes: list[str] | None = None, show_iqr: bool = False,
                           ylims: dict | None = None, note: str = "") -> None:
    """3 rows x (3 seasons x 2 bands) panel figure of per-class median profiles."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    classes = classes or [c for c in CLASS_COLORS if c in set(prof["class"])]
    ylims = ylims or y_limits(prof if show_iqr else prof.drop(columns=["q25", "q75"], errors="ignore"))
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(22, 11), facecolor="white")
    outer = fig.add_gridspec(1, 3, wspace=0.16, left=0.04, right=0.99, top=0.9, bottom=0.17)
    group_axes = []
    for gi, iid in enumerate(instances):
        season = iid.split("_")[0]
        inner = outer[gi].subgridspec(3, 2, wspace=0.28, hspace=0.42)
        axes = []
        for r, pair in enumerate(ROW_PAIRS):
            for c, band in enumerate(pair):
                ax = fig.add_subplot(inner[r, c], sharex=axes[0] if axes else None)
                d = prof[(prof.instance == iid) & (prof.band == band)]
                for cls in classes:
                    s = d[d["class"] == cls].sort_values("week")
                    if s.empty:
                        continue
                    ax.plot(s["date"], s["median"], color=CLASS_COLORS[cls], lw=1.4, marker="o", ms=2.2,
                            label=cls)
                    if show_iqr:
                        ax.fill_between(s["date"], s["q25"], s["q75"], color=CLASS_COLORS[cls], alpha=0.12, lw=0)
                ax.set_ylim(*ylims[band])
                ax.set_title(f"{SEASON_TITLES[season]} season - {band}", fontsize=8.5)
                ax.set_ylabel(BAND_LABEL[band], fontsize=7.5)
                ax.grid(True, lw=0.4, alpha=0.3)
                ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=7))
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %y"))
                for lbl in ax.get_xticklabels():
                    lbl.set_rotation(40)
                    lbl.set_ha("right")
                    lbl.set_fontsize(6.5)
                for sp in ax.spines.values():
                    sp.set_linewidth(0.6)
                axes.append(ax)
        group_axes.append(axes)
        a0 = SEASON_TITLES[season]
        si = prof[prof.instance == iid]
        rng = f"{pd.Timestamp(si.week_start.min()):%d %b %Y} – {pd.Timestamp(si.week_start.max()) + pd.Timedelta(days=6):%d %b %Y}"
        bb = [a.get_position() for a in axes]
        x0, x1 = min(b.x0 for b in bb), max(b.x1 for b in bb)
        fig.text((x0 + x1) / 2, 0.935, f"{a0} Season ({rng})", ha="center", fontsize=11, fontweight="bold")
    # vertical separators between seasonal groups
    for gi in range(len(group_axes) - 1):
        xr = max(a.get_position().x1 for a in group_axes[gi])
        xl = min(a.get_position().x0 for a in group_axes[gi + 1])
        x = (xr + xl) / 2 - 0.004
        fig.add_artist(Line2D([x, x], [0.12, 0.95], transform=fig.transFigure, color="0.35", lw=1.0))
    handles = [Line2D([], [], color=CLASS_COLORS[c], lw=2, marker="o", ms=3, label=c) for c in classes]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.035))
    fig.suptitle(title, fontsize=13, y=0.985)
    if note:
        fig.text(0.5, 0.008, note, ha="center", fontsize=7, color="0.35")
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
