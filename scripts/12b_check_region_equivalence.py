#!/usr/bin/env python
"""Stage 12b - check that site inference reproduces the training cache exactly, on real data.

    python scripts/12b_check_region_equivalence.py hot_2022 site_Suphanburi

For the val/test sample anchors inside the site: model inputs, DoY v3 features and every model's
probabilities from the region pipeline vs the cached arrays used by 11_evaluate. Expected: identical.
2026-10-14, hot_2022/site_Suphanburi: 1,338 val + 2,448 test anchors, all identical (RF |dp| <= 2e-16).
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch
from src.common.config import load_config, resolve
from src.evaluation.region_predict import *
from src.evaluation.region_predict import read_window
from src.features.store import ProcessedStore
from src.evaluation.loader import load_predictor, run_spec

iid, sname = sys.argv[1], sys.argv[2]
cfg = load_config(); season = iid.split("_")[0]
site = [s for s in cfg["experiments"]["inference"]["sites"] if s["name"] == sname][0]
r0, c0, size = site_window(site)
g = open_cube(iid)
raw, obs = read_window(g, r0, c0, size)
store = ProcessedStore(season, cfg["preprocessing"]["smoothing"], mode="nas")
meta = store.meta
T = meta["T"]
stats = store.ensure(T, splits=("train", "val", "test"))
z = preprocess_window(raw[:T], stats, cfg["preprocessing"]["smoothing"])
start = (pd.Timestamp(g.attrs["season_start"]) - pd.Timestamp("1970-01-01")).days
t0 = time.time()
doy, _ = doy_features(raw[:T], obs[:T], size, list(g.attrs["week_offset_days"]), start, meta["season_days"],
                      cfg["preprocessing"]["phenology"])
print(f"DoY window {time.time()-t0:.0f}s")
win = np.lib.stride_tricks.sliding_window_view(z, (8, 8), axis=(2, 3))
runs = pd.concat([pd.read_csv(f) for f in resolve("outputs/results").glob("runs*.csv")])
runs = runs[(runs.experiment == "A") & (runs.season == season) & runs.reused_from.isna()].drop_duplicates("run_id")
dev = torch.device("cuda")
for split in ("val", "test"):
    idx = store.index(split)
    sel = np.where((idx.instance == iid) & (idx.row >= r0) & (idx.row < r0 + size) & (idx.col >= c0) & (idx.col < c0 + size))[0]
    if not len(sel):
        print(split, "no anchors"); continue
    X, D = store.processed(T, split)
    Xc = np.asarray(X[sel]); Dc = D[sel]
    ii, jj = idx.row.to_numpy()[sel] - r0, idx.col.to_numpy()[sel] - c0
    Xr = np.moveaxis(win[:, :, ii, jj], 2, 0)
    Dr = doy[ii * size + jj]
    print(f"{split}: {len(sel)} anchors | X identical {np.array_equal(Xc, Xr)} max|d| {np.abs(Xc.astype(np.float32)-Xr).max():.2e} "
          f"| DoY identical {np.array_equal(Dc, Dr)} max|d| {np.abs(Dc-Dr).max():.2e} frac rows differ {(np.abs(Dc-Dr).max(1)>0).mean():.4f}")
    for _, row in runs.iterrows():
        pr, sp = load_predictor(row, cfg, 8, dev)
        a, b = pr(Xc, Dc), pr(Xr, Dr)
        print(f"   {row.run_id}: max|dp| {np.abs(a-b).max():.2e} argmax agree {(a.argmax(1)==b.argmax(1)).mean():.4f}")
