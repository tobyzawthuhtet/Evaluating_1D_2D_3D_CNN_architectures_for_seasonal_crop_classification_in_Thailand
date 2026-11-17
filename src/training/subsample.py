"""Training subsets: stratified, spatially spread fraction (incremental analysis speed-up), and
minimum-spacing thinning of the anchors (patch-overlap test, experiment S).

Within every class the subset takes the same fraction of each 5 km block (largest-remainder rounding,
so the class total is exactly round(fraction x class count)), so the class mix and the geographic
spread of the full training set are kept. The draw is fixed by the seed: every run that uses the same
fraction trains on exactly the same samples. Validation and test sets are never subsampled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def train_subset(index: pd.DataFrame, fraction: float, seed: int = 42) -> np.ndarray:
    """Sorted row positions of the subset (rows of the training index / training arrays)."""
    if fraction >= 1.0:
        return np.arange(len(index))
    rng = np.random.default_rng(seed)
    pos = np.arange(len(index))
    keep = []
    for _, cls in index.assign(_pos=pos).groupby("code", sort=True):
        groups = list(cls.groupby("block_id", sort=True)._pos)
        sizes = np.array([len(g) for _, g in groups], float)
        want = int(round(fraction * sizes.sum()))
        q = fraction * sizes
        base = np.floor(q).astype(int)
        extra = want - base.sum()
        if extra > 0:                                   # largest remainders get one more sample
            order = np.argsort(-(q - base), kind="stable")
            base[order[:extra]] += 1
        for (_, g), k in zip(groups, base):
            if k:
                keep.append(rng.choice(g.to_numpy(), size=k, replace=False))
    return np.sort(np.concatenate(keep))


def spaced_subset(index: pd.DataFrame, spacing: int, seed: int = 42) -> np.ndarray:
    """Sorted row positions of anchors kept >= ``spacing`` px apart (Chebyshev distance) within each season
    instance: anchors are visited in a fixed random order and one is kept unless a kept anchor lies closer.
    With spacing = patch size (8) no two kept 8x8 patches share a pixel. Instances (crop years) are thinned
    separately: the same location in another year is a different observation."""
    rng = np.random.default_rng(seed)
    keep = []
    for _, pos in index.groupby("instance", sort=True).indices.items():
        xy = index[["row", "col"]].to_numpy()[pos]
        keep.append(pos[greedy_spaced(xy, spacing, rng.permutation(len(pos)))])
    return np.sort(np.concatenate(keep))


def greedy_spaced(xy: np.ndarray, spacing: int, order: np.ndarray) -> np.ndarray:
    """Boolean mask of points kept >= ``spacing`` apart (Chebyshev): visited in ``order``, a point is kept
    unless an already kept point lies closer. ``order`` sets the priority (e.g. rarest class first)."""
    from scipy.spatial import cKDTree

    near = cKDTree(xy).query_ball_point(xy, r=spacing - 1, p=np.inf)
    dead = np.zeros(len(xy), bool)
    kept = np.zeros(len(xy), bool)
    for i in order:
        if not dead[i]:
            kept[i] = True
            dead[near[i]] = True
    return kept
