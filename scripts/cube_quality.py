#!/usr/bin/env python
"""Per-season cube quality: number of real (non-gap-filled) weekly observations
per pixel, by sensor and label class, on a random sample of 250 x 250 chunks.

    python scripts/cube_quality.py [--chunks 250]
-> outputs/diagnostics/cubes/observation_counts.csv, observation_counts_summary.csv
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import rasterio
import zarr
from rasterio.windows import Window

from src.common.config import ensure_dir, load_config, resolve

NODATA = -32768


def one(iid: str, n_chunks: int, seed: int = 0) -> pd.DataFrame:
    cfg = load_config()
    names = {c["code"]: c["name"] for c in cfg["labels"]["classes"]}
    g = zarr.open_group(str(resolve(f"data/processed/cubes/{iid}.zarr")), mode="r")
    d = g["data"]
    T, _, H, W = d.shape
    ch = d.chunks[2]
    rng = np.random.default_rng(seed)
    cells = [(r, c) for r in range(0, H, ch) for c in range(0, W, ch)]
    rows = []
    with rasterio.open(resolve(f"data/interim/harmonized_labels/{iid}/labels.tif")) as lab:
        for k in rng.choice(len(cells), size=min(n_chunks, len(cells)), replace=False):
            r, c = cells[k]
            h, w = min(ch, H - r), min(ch, W - c)
            lb = lab.read(1, window=Window(c, r, w, h))
            m = (lb > 0) & (lb < 255)
            if not m.any():
                continue
            blk = d[:, :, r:r + h, c:c + w]
            n2 = (blk[:, 0] != NODATA).sum(0)[m]
            n1 = (blk[:, 4] != NODATA).sum(0)[m]
            rows.append(pd.DataFrame({"instance": iid, "T": T, "class": [names.get(int(v), str(v)) for v in lb[m]],
                                      "s2_obs": n2, "s1_obs": n1}))
    return pd.concat(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=250)
    a = ap.parse_args()
    insts = load_config()["experiments"]["study"]["season_instances"]
    with ProcessPoolExecutor(len(insts)) as ex:
        df = pd.concat(ex.map(one, insts, [a.chunks] * len(insts)))
    out = ensure_dir("outputs/diagnostics/cubes")

    def q(x, p):
        return np.percentile(x, p)

    s = df.groupby(["instance", "class"]).agg(
        T=("T", "first"), n_px=("s2_obs", "size"),
        s2_median=("s2_obs", "median"), s2_p10=("s2_obs", lambda x: q(x, 10)),
        s2_le2_pct=("s2_obs", lambda x: 100 * (x <= 2).mean()), s2_zero_pct=("s2_obs", lambda x: 100 * (x == 0).mean()),
        s1_median=("s1_obs", "median"), s1_p10=("s1_obs", lambda x: q(x, 10))).round(1).reset_index()
    s.to_csv(out / "observation_counts_summary.csv", index=False)
    tot = df.groupby("instance").agg(T=("T", "first"), s2_median=("s2_obs", "median"),
                                    s2_p10=("s2_obs", lambda x: q(x, 10)),
                                    s2_le2_pct=("s2_obs", lambda x: 100 * (x <= 2).mean()),
                                    s1_median=("s1_obs", "median"), s1_p10=("s1_obs", lambda x: q(x, 10))).round(1)
    tot.to_csv(out / "observation_counts.csv")
    print(tot.to_string())
    print(s[s["class"].isin(["Paddy", "Cassava", "Sugarcane", "Corn"])].to_string(index=False))


if __name__ == "__main__":
    main()
