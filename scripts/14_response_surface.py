#!/usr/bin/env python
"""Stage 14 - response surfaces of the incremental analysis (experiment INC).

    python scripts/14_response_surface.py                      # OA (%), test where evaluated, else validation
    python scripts/14_response_surface.py --split val --metric macro_f1

Every INC run is one (band count, week count) pair: the first n cumulative bands (1 NDVI, 2 +EVI,
3 +SAVI, 4 +NDWI, 5 +VV, 6 +VH) x the first t weeks of the season (1, every 2nd week, full season),
for every model and season. The response surface is Z = overall accuracy over X = number of bands and
Y = number of weeks.

Outputs (outputs/incremental_analysis/<analysis>/figures/, tables in .../results/); figure names get the suffix
_macro_f1 with --metric macro_f1 (OA figures keep the plain names):
  surface3d_<season>.png          3D response surfaces of the 6 models (X bands, Y weeks, Z OA %)
  surface3d_interactive_<metric>.html   the same surfaces as rotatable / zoomable 3D plots (plotly.js), all
                                  seasons, validation and test, hover = bands, weeks (date), score, run id
  per_pair/<season>_<model>.png   large 3D surface + the same surface as a heatmap (contours, best pair,
                                  earliest week reaching 95 % of the best) + OA-vs-weeks and OA-vs-bands curves
  heatmap_<season>.png            the 6 heatmaps side by side (common colour scale)
  curves_weeks_<season>.png       OA vs weeks, one panel per model, one line per band count
  curves_bands_<season>.png       OA vs band count, one panel per model, one line per week count
  response_surface_<split>.csv    long table (model, season, n_bands, weeks, score, run_id)
  response_surface_summary_<split>.csv   best pair, full-season/all-band score, earliest week >= 95 %
3D surfaces are drawn as a smoothing bicubic B-spline through the scored pairs (--smooth spline, default;
scipy RectBivariateSpline, smoothing chosen so the residual RMS is ~--smooth-rms: 0.5 pp OA / 0.005 macro-F1),
clipped to the range of the data; the scored pairs are always shown as points, and the best pair (red star) is
the best SCORED pair, never a value of the fitted surface. The band axis is ordinal (cumulative band sets), so
the surface between band counts is a visual aid only. --smooth none draws the raw grid.
Missing pairs (not trained / not evaluated yet) are left out, so the figures can be refreshed while
training runs. Test scores are reported, never used to choose anything.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.config import ensure_dir, load_config, resolve
from src.evaluation.loader import _parse_list
from src.training.experiments import inc_weeks
from src.training.layout import paths

MODELS = [("cnn1d", "1D CNN"), ("cnn1d_lstm", "1D CNN-LSTM"), ("cnn2d", "2D CNN"), ("cnn3d", "3D CNN"),
          ("cnn3d_doy", "3D CNN + DoY"), ("random_forest", "Random Forest")]
BAND_LABELS = ["NDVI", "+EVI", "+SAVI", "+NDWI", "+VV", "+VH"]
SEASONS = ["cool", "hot", "wet"]
LAY = paths("INC")


def load(split: str, metric: str) -> tuple[pd.DataFrame, str]:
    rdir = resolve(LAY["results"])
    fs = sorted(rdir.glob("runs*.csv")) if rdir.exists() else []
    if not fs:
        sys.exit(f"no incremental-analysis results yet in {rdir}")
    runs = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True).drop_duplicates("run_id", keep="last")
    runs = runs[runs.experiment == "INC"]
    runs["n_bands"] = runs.bands.map(lambda b: len(_parse_list(b)))
    test_p = rdir / "test_metrics.csv"
    test = pd.read_csv(test_p) if test_p.exists() else pd.DataFrame(columns=["run_id", metric])
    if split == "auto":
        split = "test" if len(test) and runs.run_id.isin(test.run_id).all() else "val"
    if split == "test":
        d = runs.merge(test[["run_id", metric]].rename(columns={metric: "score"}), on="run_id", how="inner")
    else:
        d = runs.assign(score=runs[f"val_{metric}"])
    d = d.rename(columns={"T_use": "weeks"})[["model", "season", "n_bands", "weeks", "score", "run_id"]]
    return d.dropna(subset=["score"]), split


def grid(d: pd.DataFrame, model: str, season: str, W: list[int]) -> np.ndarray:
    """(6 band sets, len(W) week counts) score grid; W = the configured week counts."""
    z = np.full((6, len(W)), np.nan)
    for r in d[(d.model == model) & (d.season == season)].itertuples():
        if r.weeks in W:
            z[r.n_bands - 1, W.index(r.weeks)] = r.score
    return z


def edges(W: list[int]) -> np.ndarray:
    """Cell edges around the (possibly unevenly spaced) week counts."""
    w = np.asarray(W, float)
    if len(w) == 1:
        return np.array([w[0] - 0.5, w[0] + 0.5])
    mid = (w[1:] + w[:-1]) / 2
    return np.concatenate([[w[0] - (mid[0] - w[0])], mid, [w[-1] + (w[-1] - mid[-1])]])


def earliest_95(z: np.ndarray, W: list[int]) -> list[float]:
    """Per band set: earliest week whose score reaches 95 % of the model's best score (NaN if never)."""
    if np.isnan(z).all():
        return [np.nan] * 6
    thr = 0.95 * np.nanmax(z)
    out = []
    for row in z:
        ok = np.where(row >= thr)[0]
        out.append(float(W[ok[0]]) if len(ok) else np.nan)
    return out


def heatmap(ax, z: np.ndarray, W: list[int], vmin: float, vmax: float, title: str, annotate: bool):
    im = ax.pcolormesh(edges(W), np.arange(0.5, 7.0, 1.0), np.ma.masked_invalid(z), cmap="viridis",
                       vmin=vmin, vmax=vmax, shading="flat")
    if np.isfinite(z).sum() >= 4 and np.isfinite(z).all(axis=0).sum() >= 2:
        X, Y = np.meshgrid(W, np.arange(1, 7))
        zf = np.ma.masked_invalid(z)
        try:
            cs = ax.contour(X, Y, zf, levels=np.linspace(vmin, vmax, 9)[1:-1], colors="white", linewidths=0.5, alpha=0.7)
            ax.clabel(cs, fmt="%.2f", fontsize=5)
        except (ValueError, TypeError):
            pass
    if np.isfinite(z).any():
        i, j = np.unravel_index(np.nanargmax(z), z.shape)
        ax.plot(W[j], i + 1, marker="*", ms=9, mec="black", mfc="red", mew=0.6)
        e95 = earliest_95(z, W)
        ys = [k + 1 for k, w in enumerate(e95) if w == w]
        ax.plot([w for w in e95 if w == w], ys, "w--", lw=1.0, marker="o", ms=2.5, label="earliest week >= 95 % of best")
    if annotate:
        for (i, j), v in np.ndenumerate(z):
            if v == v:
                txt = f"{v:.1f}" if vmax > 1.5 else f"{v:.2f}".lstrip("0")   # OA % vs 0-1 scores
                ax.text(W[j], i + 1, txt, ha="center", va="center", fontsize=4.5,
                        color="white" if v < (vmin + vmax) / 2 else "black")
    ax.set_yticks(range(1, 7), [f"{k} ({l})" for k, l in enumerate(BAND_LABELS, 1)], fontsize=7)
    ax.set_ylabel("number of bands", fontsize=7)
    ax.set_xticks(W)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_xlabel("weeks of the season used", fontsize=7)
    ax.set_title(title, fontsize=8, fontweight="bold")
    return im


def week_curves(ax, z: np.ndarray, W: list[int], title: str, vmin, vmax):
    cols = plt.cm.plasma(np.linspace(0, 0.85, 6))
    for k in range(6):
        ok = np.isfinite(z[k])
        if ok.any():
            ax.plot(np.asarray(W)[ok], z[k][ok], marker=".", ms=3, lw=1, color=cols[k], label=BAND_LABELS[k])
    ax.set_ylim(vmin, vmax)
    ax.set_xticks(W)
    ax.set_xlabel("weeks", fontsize=7); ax.tick_params(labelsize=7); ax.grid(alpha=0.3)
    ax.set_title(title, fontsize=8, fontweight="bold")


def band_curves(ax, z: np.ndarray, W: list[int], title: str, vmin, vmax):
    T = W[-1]
    have = [w for k, w in enumerate(W) if np.isfinite(z[:, k]).any()]
    want = sorted({1, max(1, T // 4), max(1, T // 2), max(1, 3 * T // 4), T})
    weeks = sorted({min(have, key=lambda h: abs(h - w)) for w in want}) if have else []
    cols = plt.cm.viridis(np.linspace(0, 0.9, max(1, len(weeks))))
    for c, w in zip(cols, weeks):
        col = z[:, W.index(w)]
        ok = np.isfinite(col)
        ax.plot(np.arange(1, 7)[ok], col[ok], marker="o", ms=3, lw=1, color=c, label=f"week {w}")
    ax.set_xticks(range(1, 7), BAND_LABELS, fontsize=6, rotation=30)
    ax.set_ylim(vmin, vmax); ax.tick_params(labelsize=7); ax.grid(alpha=0.3)
    ax.set_title(title, fontsize=8, fontweight="bold")


SMOOTH = {"method": "spline", "rms": None}          # set from the command line in main()


def smooth_surface(z: np.ndarray, W: list[int], rms: float, nb: int = 51, nw: int | None = None):
    """Smoothing bicubic B-spline through a complete (6 bands x weeks) grid -> (bands, weeks, Z) on a fine grid,
    clipped to the data range. None if the grid is incomplete or too small for a cubic fit."""
    if not np.isfinite(z).all() or len(W) < 4:
        return None
    from scipy.interpolate import RectBivariateSpline

    spl = RectBivariateSpline(np.arange(1, 7), np.asarray(W, float), z, kx=3, ky=3, s=z.size * rms ** 2)
    bf = np.linspace(1, 6, nb)
    wf = np.linspace(W[0], W[-1], nw or (2 * (W[-1] - W[0]) + 1))
    return bf, wf, np.clip(spl(bf, wf), np.nanmin(z), np.nanmax(z))


def surface3d(ax, z: np.ndarray, W: list[int], vmin: float, vmax: float, zlabel: str, title: str):
    """Response surface: X = number of bands (cumulative), Y = number of weeks, Z = score."""
    B, Wk = np.meshgrid(np.arange(1, 7), W, indexing="ij")          # (6, len(W))
    full = np.isfinite(z).all(axis=0)                               # week counts with all 6 band sets scored
    sm = smooth_surface(z, W, SMOOTH["rms"]) if SMOOTH["method"] == "spline" else None
    if sm is not None:
        Bf, Wf = np.meshgrid(sm[0], sm[1], indexing="ij")
        ax.plot_surface(Bf, Wf, sm[2], cmap="viridis", vmin=vmin, vmax=vmax, rstride=1, cstride=1,
                        linewidth=0, alpha=0.9, antialiased=True)
    elif full.sum() >= 2:
        ax.plot_surface(B[:, full], Wk[:, full], z[:, full], cmap="viridis", vmin=vmin, vmax=vmax,
                        edgecolor="k", linewidth=0.25, alpha=0.95, antialiased=True)
    ok = np.isfinite(z)
    ax.scatter(B[ok], Wk[ok], z[ok], c=z[ok], cmap="viridis", vmin=vmin, vmax=vmax, s=7, depthshade=False,
               edgecolors="k", linewidths=0.2)
    if ok.any():
        i, j = np.unravel_index(np.nanargmax(z), z.shape)
        ax.scatter([i + 1], [W[j]], [z[i, j]], marker="*", s=90, c="red", edgecolors="k", linewidths=0.5,
                   depthshade=False, zorder=10)
    ax.set_xlabel("number of bands", fontsize=7, labelpad=2)
    ax.set_ylabel("number of weeks", fontsize=7, labelpad=2)
    ax.set_zlabel(zlabel, fontsize=7, labelpad=2)
    ax.set_xticks(range(1, 7))
    ax.set_yticks(W[::2] if len(W) > 8 else W)
    ax.set_zlim(vmin, vmax)
    ax.tick_params(labelsize=6, pad=0)
    ax.view_init(elev=24, azim=-135)
    ax.set_title(title, fontsize=8.5, fontweight="bold")


def write_interactive(metric: str, mname: str, ts: dict, stride: int, fdir: Path) -> Path:
    """Standalone HTML with rotatable 3D surfaces (plotly.js from a CDN): season x split buttons, 6 models."""
    from importlib.util import module_from_spec, spec_from_file_location

    sp = spec_from_file_location("earliness", Path(__file__).parent / "16_earliness_analysis.py")
    early = module_from_spec(sp)
    sp.loader.exec_module(early)
    data = {}
    for split in ("val", "test"):
        d, got = load(split, metric)
        if got != split or d.empty:
            continue
        if metric == "overall_accuracy":
            d["score"] = 100 * d["score"]
        for season in SEASONS:
            W = inc_weeks(ts[season], stride)
            ds = d[d.season == season]
            if ds.empty:
                continue
            ids = {(r.model, r.n_bands, r.weeks): r.run_id for r in ds.itertuples()}
            data.setdefault(season, {"weeks": W, "dates": [early.week_date(season, w) for w in W], "splits": {}})
            S = data[season]["splits"][split] = {}
            for m, _ in MODELS:
                z = grid(ds, m, season, W)
                S[m] = {"z": [[None if v != v else round(float(v), 4) for v in row] for row in z],
                        "ids": [[ids.get((m, b, w), "") for w in W] for b in range(1, 7)]}
                sm = smooth_surface(z, W, SMOOTH["rms"], nb=26)
                if sm is not None:
                    S[m]["smooth"] = {"b": [round(float(v), 3) for v in sm[0]], "w": [round(float(v), 3) for v in sm[1]],
                                      "z": [[round(float(v), 4) for v in row] for row in sm[2].T]}   # rows = weeks
    out = fdir / f"surface3d_interactive_{metric}.html"
    html = INTERACTIVE.replace("__DATA__", json.dumps(data)).replace("__RMS__", f"{SMOOTH['rms']:g}").replace("__MODELS__", json.dumps(MODELS)) \
        .replace("__BANDS__", json.dumps(BAND_LABELS)).replace("__METRIC__", mname)
    out.write_text(html)
    print(f"interactive 3D surfaces: {out}")
    return out


INTERACTIVE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>INC response surfaces</title>
<script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js" charset="utf-8"></script>
<style>
:root { --bg: #f6f7f9; --panel: #fff; --fg: #1d2330; --muted: #5b6475; --line: #d9dde3; --acc: #0072B2; }
@media (prefers-color-scheme: dark) { :root { --bg: #14171c; --panel: #1d2128; --fg: #e5e7eb; --muted: #9aa3b2; --line: #333a45; --acc: #56B4E9; } }
body { margin: 0; padding: 16px; background: var(--bg); color: var(--fg); font: 14px/1.4 system-ui, sans-serif; }
h1 { font-size: 18px; margin: 0 0 4px; } .meta { color: var(--muted); font-size: 12px; }
.bar { display: flex; gap: 6px; flex-wrap: wrap; margin: 10px 0; align-items: center; }
button { border: 1px solid var(--line); background: var(--panel); color: var(--fg); border-radius: 6px; padding: 4px 12px; cursor: pointer; }
button.on { background: var(--acc); border-color: var(--acc); color: #fff; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(420px, 1fr)); gap: 10px; }
.cell { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; height: 400px; }
</style></head><body>
<h1>Incremental analysis - 3D response surfaces (__METRIC__)</h1>
<div class="meta">X = number of cumulative bands (NDVI, +EVI, +SAVI, +NDWI, +VV, +VH) · Y = weeks of data from the season
start · Z = score. Drag to rotate, scroll to zoom, hover for the run. Common colour / Z scale per season and split.
Models trained on a 25 % stratified training subset, at most 10 epochs. Test scores are reported, never used for selection.</div>
<div class="bar"><b>Season</b> <span id="seasons"></span> &nbsp; <b>Split</b> <span id="splits"></span>
<b>Surface</b> <button id="smB" class="on" onclick="smooth=true;draw()">B-spline smoothed</button>
<button id="rawB" onclick="smooth=false;draw()">raw grid</button>
<button id="sync" title="apply the camera of the last rotated plot to all six">sync views</button></div>
<div class="meta">Smoothed: bicubic smoothing B-spline through the scored pairs (residual RMS ~__RMS__), clipped to the data range;
black points = the scored pairs (hover them for the run), red diamond = best scored pair. Bands are ordinal, so the
surface between band counts is a visual aid only.</div>
<div class="grid" id="grid"></div>
<script>
const DATA = __DATA__, MODELS = __MODELS__, BANDS = __BANDS__;
let season = Object.keys(DATA)[0], split = 'test', lastCam = null, smooth = true;
const dark = matchMedia('(prefers-color-scheme: dark)').matches, fg = dark ? '#e5e7eb' : '#1d2330';
function buttons() {
  document.getElementById('seasons').innerHTML = Object.keys(DATA).map(s => `<button class="${s === season ? 'on' : ''}" onclick="season='${s}';draw()">${s}</button>`).join(' ');
  const sp = Object.keys(DATA[season].splits);
  if (!sp.includes(split)) split = sp[0];
  document.getElementById('splits').innerHTML = sp.map(s => `<button class="${s === split ? 'on' : ''}" onclick="split='${s}';draw()">${s === 'val' ? 'validation' : 'test'}</button>`).join(' ');
}
function draw() {
  buttons();
  document.getElementById('smB').className = smooth ? 'on' : '';
  document.getElementById('rawB').className = smooth ? '' : 'on';
  const g = DATA[season], S = g.splits[split], box = document.getElementById('grid');
  const vals = Object.values(S).flatMap(m => m.z.flat()).filter(v => v !== null);
  const q = Math.max(...vals) > 1.5 ? 5 : 0.05;
  const lo = Math.floor(Math.min(...vals) / q) * q, hi = Math.ceil(Math.max(...vals) / q) * q;
  MODELS.forEach(([k, name]) => {
    let div = document.getElementById('p_' + k);
    if (!div) { div = document.createElement('div'); div.id = 'p_' + k; div.className = 'cell'; box.appendChild(div); }
    const m = S[k], z = m.z;                                       // rows = bands 1..6, cols = week counts
    const zt = g.weeks.map((w, j) => z.map(r => r[j]));             // surface: rows = weeks, cols = bands
    const text = g.weeks.map((w, j) => z.map((r, b) => `${BANDS[b]} (${b + 1} bands)<br>${w} weeks (to ${g.dates[j]})<br>score ${r[j] === null ? 'n/a' : r[j].toFixed(q === 5 ? 1 : 3)}<br>${m.ids[b][j]}`));
    let best = null; z.forEach((r, b) => r.forEach((v, j) => { if (v !== null && (!best || v > best[2])) best = [b + 1, g.weeks[j], v]; }));
    const pts = []; z.forEach((r, b) => r.forEach((v, j) => { if (v !== null) pts.push([b + 1, g.weeks[j], v, text[j][b]]); }));
    const sm = smooth && m.smooth;
    const surf = sm
      ? { type: 'surface', x: m.smooth.b, y: m.smooth.w, z: m.smooth.z,
          hovertemplate: `bands %{x:.1f}<br>weeks %{y:.1f}<br>fitted %{z:.${q === 5 ? 1 : 3}f}<extra>B-spline</extra>` }
      : { type: 'surface', x: [1, 2, 3, 4, 5, 6], y: g.weeks, z: zt, text, hoverinfo: 'text' };
    const data = [
      { ...surf, cmin: lo, cmax: hi, colorscale: 'Viridis', showscale: false, opacity: 0.92,
        contours: { z: { show: true, usecolormap: true, project: { z: true }, width: 1 } } },
      { type: 'scatter3d', mode: 'markers', x: pts.map(p => p[0]), y: pts.map(p => p[1]), z: pts.map(p => p[2]),
        text: pts.map(p => p[3]), hoverinfo: 'text', marker: { size: 2.5, color: dark ? '#eee' : '#111' } },
      { type: 'scatter3d', mode: 'markers', x: [best[0]], y: [best[1]], z: [best[2]], hoverinfo: 'skip',
        marker: { size: 5, color: '#d62728', symbol: 'diamond' } }];
    const ax = (t, extra) => ({ title: { text: t, font: { size: 11, color: fg } }, tickfont: { size: 9, color: fg }, gridcolor: dark ? '#444' : '#ddd', ...extra });
    const layout = { title: { text: `${name} - best ${best[2].toFixed(q === 5 ? 1 : 3)} (${best[0]} bands, ${best[1]} wk)`, font: { size: 12, color: fg } },
      margin: { l: 0, r: 0, t: 30, b: 0 }, paper_bgcolor: 'rgba(0,0,0,0)', showlegend: false,
      scene: { xaxis: ax('bands', { range: [1, 6], dtick: 1 }), yaxis: ax('weeks', { range: [1, g.weeks.at(-1)] }),
               zaxis: ax('__METRIC__', { range: [lo, hi] }), camera: lastCam || { eye: { x: 1.6, y: -1.6, z: 0.9 } }, aspectmode: 'cube' } };
    Plotly.react(div, data, layout, { displaylogo: false, responsive: true,
      toImageButtonOptions: { format: 'png', filename: `surface_${season}_${split}_${k}`, scale: 2 } });
    div.removeAllListeners && div.removeAllListeners('plotly_relayout');
    div.on('plotly_relayout', e => { if (e['scene.camera']) lastCam = e['scene.camera']; });
  });
}
document.getElementById('sync').onclick = () => lastCam && MODELS.forEach(([k]) => Plotly.relayout('p_' + k, { 'scene.camera': lastCam }));
if (typeof Plotly === 'undefined') document.getElementById('grid').textContent = 'plotly.js could not be loaded (needs internet access to cdn.jsdelivr.net).';
else draw();
</script></body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["auto", "val", "test"], default="auto")
    ap.add_argument("--metric", default="overall_accuracy", choices=["macro_f1", "overall_accuracy"])
    ap.add_argument("--smooth", choices=["spline", "none"], default="spline",
                    help="3D surfaces: smoothing bicubic B-spline (default) or the raw grid")
    ap.add_argument("--smooth-rms", type=float, help="target residual RMS of the spline (default 0.5 pp OA, 0.005 F1)")
    args = ap.parse_args()
    SMOOTH["method"] = args.smooth
    SMOOTH["rms"] = args.smooth_rms or (0.5 if args.metric == "overall_accuracy" else 0.005)
    cfg = load_config()
    ts = cfg["preprocessing"]["temporal"]["timesteps"]
    stride = cfg["experiments"]["training"].get("incremental_week_stride", 1)
    d, split = load(args.split, args.metric)
    mname = {"macro_f1": "macro-F1", "overall_accuracy": "OA (%)"}[args.metric]
    if args.metric == "overall_accuracy":                         # OA shown as a percentage
        d["score"] = 100 * d["score"]
    lab = f"{split} {mname}"
    sfx = "" if args.metric == "overall_accuracy" else f"_{args.metric}"
    fdir, pdir = ensure_dir(LAY["figures"]), ensure_dir(f"{LAY['figures']}/per_pair")
    rdir = ensure_dir(LAY["results"])
    d.to_csv(rdir / f"response_surface_{split}.csv", index=False)
    summ = []
    print(f"{len(d)} scored pairs ({lab})")
    for season in SEASONS:
        W = inc_weeks(ts[season], stride)
        zs = {m: grid(d, m, season, W) for m, _ in MODELS}
        allv = np.concatenate([z[np.isfinite(z)] for z in zs.values()]) if any(np.isfinite(z).any() for z in zs.values()) else np.array([])
        if not len(allv):
            continue
        q = 5.0 if args.metric == "overall_accuracy" else 0.05
        vmin, vmax = np.floor(allv.min() / q) * q, np.ceil(allv.max() / q) * q
        # ---- per (model, season) pair -------------------------------------------------------
        for m, name in MODELS:
            z = zs[m]
            if not np.isfinite(z).any():
                continue
            fig = plt.figure(figsize=(14, 7.4))
            gs = fig.add_gridspec(2, 3, width_ratios=[1.6, 1, 1], hspace=0.42, wspace=0.32)
            ax3 = fig.add_subplot(gs[:, 0], projection="3d")
            surface3d(ax3, z, W, vmin, vmax, lab, f"Response surface: {lab} vs bands x weeks")
            ax = fig.add_subplot(gs[0, 1:])
            im = heatmap(ax, z, W, vmin, vmax, "same surface seen from above", annotate=True)
            fig.colorbar(im, ax=ax, shrink=0.85, label=lab)
            ax.legend(loc="lower right", fontsize=6, framealpha=0.8)
            a1 = fig.add_subplot(gs[1, 1]); week_curves(a1, z, W, "score vs weeks (per band count)", vmin, vmax)
            a1.legend(fontsize=5.5, ncol=2); a1.set_ylabel(lab, fontsize=7)
            a2 = fig.add_subplot(gs[1, 2]); band_curves(a2, z, W, "score vs band count (per week count)", vmin, vmax)
            a2.legend(fontsize=5.5)
            n = int(np.isfinite(z).sum())
            fig.suptitle(f"Incremental analysis - {name}, {season} season ({n}/{z.size} band x week pairs)", fontsize=11)
            fig.savefig(pdir / f"{season}_{m}{sfx}.png", dpi=170, bbox_inches="tight")
            plt.close(fig)
            i, j = np.unravel_index(np.nanargmax(z), z.shape)
            e95 = earliest_95(z, W)
            summ.append({"season": season, "model": m, "pairs_scored": n, "pairs_total": z.size,
                         "best_score": float(z[i, j]), "best_n_bands": int(i + 1), "best_weeks": int(W[j]),
                         "full_season_all_bands": float(z[5, -1]) if z[5, -1] == z[5, -1] else np.nan,
                         **{f"earliest_week_95pct_{BAND_LABELS[k].strip('+')}": e95[k] for k in range(6)}})
        # ---- season overviews ------------------------------------------------------------------
        fig = plt.figure(figsize=(15, 9))
        for k, (m, name) in enumerate(MODELS, 1):
            ax = fig.add_subplot(2, 3, k, projection="3d")
            if np.isfinite(zs[m]).any():
                surface3d(ax, zs[m], W, vmin, vmax, lab, name)
            else:
                ax.set_title(f"{name} - no runs yet", fontsize=8.5); ax.set_axis_off()
        fig.suptitle(f"{season} season - response surfaces: {lab} vs number of bands x number of weeks "
                     f"(red star: best pair; {'B-spline smoothed surface, points = scored pairs' if SMOOTH['method'] == 'spline' else 'raw grid'})", fontsize=11)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.03, wspace=0.08, hspace=0.12)
        fig.savefig(fdir / f"surface3d_{season}{sfx}.png", dpi=170)
        plt.close(fig)
        for kind in ("heatmap", "curves_weeks", "curves_bands"):
            fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), squeeze=False)
            for ax, (m, name) in zip(axes.ravel(), MODELS):
                z = zs[m]
                if not np.isfinite(z).any():
                    ax.text(0.5, 0.5, "no runs yet", ha="center", va="center", color="#888", transform=ax.transAxes)
                    ax.set_title(name, fontsize=8, fontweight="bold"); ax.set_xticks([]); ax.set_yticks([])
                    continue
                if kind == "heatmap":
                    im = heatmap(ax, z, W, vmin, vmax, name, annotate=False)
                elif kind == "curves_weeks":
                    week_curves(ax, z, W, name, vmin, vmax)
                else:
                    band_curves(ax, z, W, name, vmin, vmax)
            if kind == "heatmap":
                fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label=lab)
                fig.suptitle(f"{season} season - {lab} response surfaces (red star: best pair; white dashed: "
                             f"earliest week reaching 95 % of the model's best)", fontsize=10)
            else:
                h, l = next(((a.get_legend_handles_labels()) for a in axes.ravel() if a.get_legend_handles_labels()[0]), ([], []))
                fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=7, frameon=False)
                fig.suptitle(f"{season} season - {lab} vs " + ("weeks (one line per band set)" if kind == "curves_weeks"
                                                               else "band set (one line per week count)"), fontsize=10)
                fig.subplots_adjust(bottom=0.12, hspace=0.35)
            fig.savefig(fdir / f"{kind}_{season}{sfx}.png", dpi=160, bbox_inches="tight")
            plt.close(fig)
        print(f"{season}: figures written")
    pd.DataFrame(summ).to_csv(rdir / f"response_surface_summary_{split}{sfx}.csv", index=False)
    write_interactive(args.metric, mname, ts, stride, fdir)
    print(f"figures: {fdir}")


if __name__ == "__main__":
    main()
