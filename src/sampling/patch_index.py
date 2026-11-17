"""Patch-anchor index: which pixels may serve as the centre of an 8 x 8 sample.

Every model is evaluated on the SAME targets: the anchor (centre) pixel of an
eligible patch. Pixel models (RF, 1D CNN, 1D CNN-LSTM) read the anchor's time
series; patch models (2D/3D CNN) read the 8 x 8 footprint around it. The
footprint of anchor (r, c) is rows r-4..r+3, cols c-4..c+3 (same convention as
the split audit, and as scipy's size-8 filters).

An anchor is eligible when
* its label is a model class (not 0 = unlabelled, not 255 = excluded);
* it is not a parcel-boundary pixel (conflict bit 4) -> unreliable ground truth;
* the whole footprint lies in the anchor's partition (train / val / test);
* the anchor's class covers >= ``min_label_purity`` of the footprint, so the
  centre label IS the majority label (purity > 0.5);
* the footprint lies inside the grid.
Missing-observation screening needs the cube and happens at extraction time.

Candidates are thinned per (block, class) so that the index stays small and
spatially spread; the final per-class caps and the per-parcel cap are applied
in ``select_samples``.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from scipy import ndimage

from ..common.config import resolve

PATCH = 8
HALO_LO, HALO_HI = 4, 3          # footprint rows/cols relative to the anchor: -4 .. +3
PARTS = {1: "train", 2: "val", 3: "test"}
BOUNDARY_BIT = 4


def _read(path, win):
    with rasterio.open(path) as s:
        return s.read(1, window=win, boundless=True, fill_value=0)


def _spaced_in_block(idx: np.ndarray, size: int, spacing: int, cap: int, rng) -> np.ndarray:
    """Greedy random thinning of flat block indices to anchors >= ``spacing`` px apart (Chebyshev), at most ``cap``.
    Visits the anchors in random order and keeps one unless a kept anchor lies closer (occupancy mask), so the
    kept set is spread over the whole block even when the cap stops the visit early."""
    rr, cc = np.unravel_index(idx, (size, size))
    occ = np.zeros((size + 2 * spacing, size + 2 * spacing), bool)
    keep = []
    for i in rng.permutation(idx.size):
        r, c = rr[i] + spacing, cc[i] + spacing
        if occ[r, c]:
            continue
        keep.append(idx[i])
        occ[r - spacing + 1:r + spacing, c - spacing + 1:c + spacing] = True
        if len(keep) >= cap:
            break
    return np.asarray(keep, dtype=idx.dtype)


def block_candidates(iid: str, r0: int, c0: int, size: int, class_codes: list[int], min_purity: float,
                     max_per_class: int, seed: int, H: int, W: int, train_spacing: int = 0) -> pd.DataFrame:
    """Eligible anchors inside one block (core window), thinned per class. ``train_spacing`` > 0: TRAIN anchors
    are thinned to >= that many px apart within the block (from the full eligible set) before the cap."""
    lab_dir = resolve(f"data/interim/harmonized_labels/{iid}")
    win = Window(c0 - HALO_LO, r0 - HALO_LO, size + PATCH, size + PATCH)   # core + halo
    lab = _read(lab_dir / "labels.tif", win)
    if not np.isin(lab, class_codes).any():
        return pd.DataFrame()
    split = _read(resolve(f"data/processed/spatial_splits/{iid}/split.tif"), win)
    conflict = _read(lab_dir / "conflict_flag.tif", win)
    vid = _read(lab_dir / "vector_id.tif", win)
    # footprint split homogeneity: min == max == anchor split, and > 0
    smin = ndimage.minimum_filter(split, size=PATCH, mode="constant", cval=0)
    smax = ndimage.maximum_filter(split, size=PATCH, mode="constant", cval=0)
    core = (slice(HALO_LO, HALO_LO + size), slice(HALO_LO, HALO_LO + size))
    rng = np.random.default_rng(seed)
    rows = []
    rr_all, cc_all = np.mgrid[r0:r0 + size, c0:c0 + size]
    inside = (rr_all >= HALO_LO) & (rr_all < H - HALO_HI) & (cc_all >= HALO_LO) & (cc_all < W - HALO_HI)
    for code in class_codes:
        m = lab == code
        if not m[core].any():
            continue
        purity = ndimage.uniform_filter(m.astype(np.float32), size=PATCH, mode="constant", cval=0.0)
        ok = (m & ((conflict & BOUNDARY_BIT) == 0) & (split > 0) & (smin == split) & (smax == split)
              & (purity >= min_purity))[core] & inside
        ok &= (rr_all < H) & (cc_all < W)
        idx = np.flatnonzero(ok)
        if idx.size == 0:
            continue
        n_elig = idx.size
        if train_spacing:
            tr = split[core].ravel()[idx] == 1
            other = idx[~tr]
            if other.size > max_per_class:
                other = rng.choice(other, size=max_per_class, replace=False)
            idx = np.concatenate([_spaced_in_block(idx[tr], size, train_spacing, max_per_class, rng), other])
        elif idx.size > max_per_class:
            idx = rng.choice(idx, size=max_per_class, replace=False)
        rr, cc = np.unravel_index(idx, (size, size))
        rows.append(pd.DataFrame({
            "row": (rr + r0).astype(np.int32), "col": (cc + c0).astype(np.int32), "code": np.int16(code),
            "split": split[core][rr, cc].astype(np.int8), "purity": purity[core][rr, cc].astype(np.float32),
            "vector_id": vid[core][rr, cc].astype(np.int64), "n_eligible_in_block": np.int32(n_elig)}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def build_candidates(iid: str, class_codes: list[int], min_purity: float = 0.6, block_px: int = 500,
                     max_per_class_block: int = 400, seed: int = 42, workers: int = 12,
                     blocks: list[tuple[int, int]] | None = None, train_spacing: int = 0) -> pd.DataFrame:
    """Candidate anchors for one season instance (all blocks, or the given (row, col) block ids).

    ``train_spacing`` > 0: no two TRAIN anchors (any class) closer than that many px (Chebyshev); with 8 no two
    8x8 training patches share a pixel. Thinned per block and class first, then a pass over the whole instance
    resolves pairs across block borders and classes, visiting the rarest class first (Corn keeps its anchors)."""
    with rasterio.open(resolve(f"data/interim/harmonized_labels/{iid}/labels.tif")) as s:
        H, W = s.height, s.width
    if blocks is None:
        blocks = [(br, bc) for br in range((H + block_px - 1) // block_px) for bc in range((W + block_px - 1) // block_px)]
    args = [(iid, br * block_px, bc * block_px, block_px, class_codes, min_purity, max_per_class_block,
             seed + br * 1000 + bc, H, W, train_spacing) for br, bc in blocks]
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(block_candidates, *zip(*args)))
    df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    df["instance"] = iid
    df["block_id"] = "b" + (df.row // block_px).astype(str).str.zfill(3) + "_" + (df.col // block_px).astype(str).str.zfill(3)
    df["partition"] = df.split.map(PARTS)
    if train_spacing:
        from ..training.subsample import greedy_spaced

        tr = df[df.partition == "train"].reset_index(drop=True)
        rank = tr.code.map(tr.code.value_counts().rank(method="first")).to_numpy()   # rarest class first
        order = np.lexsort((np.random.default_rng(seed).random(len(tr)), rank))
        keep = greedy_spaced(tr[["row", "col"]].to_numpy(), train_spacing, order)
        df = pd.concat([tr[keep], df[df.partition != "train"]], ignore_index=True)
    return df


def select_samples(cand: pd.DataFrame, caps: dict[str, int], max_per_parcel: int, seed: int = 42,
                   oversample: float = 1.3) -> pd.DataFrame:
    """Per (partition, class) random selection up to ``caps[partition] * oversample``.

    * at most ``max_per_parcel`` anchors per survey parcel (vector_id > 0);
    * ESRI classes (no parcel) are spread by drawing evenly across blocks.
    ``oversample`` leaves spare candidates to replace patches dropped later for
    missing observations; the final cap is enforced after extraction.
    """
    rng = np.random.default_rng(seed)
    out = []
    for (part, code), g in cand.groupby(["partition", "code"]):
        cap = int(caps[part] * oversample)
        g = g.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
        parcel = g.vector_id > 0
        gp = g[parcel].groupby("vector_id").head(max_per_parcel)
        gb = g[~parcel]
        if len(gb):   # round-robin over blocks for ESRI-only pixels
            gb = gb.assign(_k=gb.groupby("block_id").cumcount()).sort_values("_k").drop(columns="_k")
        g = pd.concat([gp, gb])
        if len(g) > cap:
            g = g.iloc[:cap] if len(gb) else g.sample(n=cap, random_state=int(rng.integers(1 << 31)))
        out.append(g)
    sel = pd.concat(out, ignore_index=True)
    sel["sample_id"] = (sel.instance + "_" + sel.partition + "_" + sel.row.astype(str) + "_" + sel.col.astype(str))
    return sel
