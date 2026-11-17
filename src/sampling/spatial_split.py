"""Geographic train / validation / test partitioning.

Design
------
* The analysis grid is tiled into square blocks (``block_size_m``). Each block
  belongs to exactly one partition; one assignment is shared by every season
  instance, model and experiment.
* Blocks are assigned by a class-stratified local search: the objective is the
  squared deviation of each partition's share of every (season instance x
  class) labelled-pixel count from the target fractions, so rare classes
  (Corn) are spread over all partitions where possible.
* A buffer removes pixels within ``buffer_half_px`` of a block of another
  partition, so partitions are separated by a gap of 2 * buffer_half_px pixels.
  Patch samplers additionally require the WHOLE patch footprint to lie inside
  one partition (checked by ``patch_center_masks``), so no pixel is ever
  shared between partitions.
* Object level: per season instance, a parcel whose pixels fall in more than
  one partition keeps only the pixels of its majority partition; the rest are
  excluded. Identical parcel geometries re-surveyed in other years occupy the
  same pixels and therefore always fall in the same partition.

Partition codes: 0 = none (outside AOI / buffer / excluded), 1 = train,
2 = val, 3 = test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

PARTS = {1: "train", 2: "val", 3: "test"}


# ---------------------------------------------------------------------------
# block statistics
# ---------------------------------------------------------------------------
def block_shape(grid, block_px: int) -> tuple[int, int]:
    return int(np.ceil(grid.height / block_px)), int(np.ceil(grid.width / block_px))


def block_class_counts(label_path, grid, block_px: int, codes: list[int], aoi_mask_fn=None) -> np.ndarray:
    """(n_block_rows, n_block_cols, n_codes) labelled-pixel counts, read in block-row strips."""
    import rasterio
    from rasterio.windows import Window

    nbr, nbc = block_shape(grid, block_px)
    lut = np.full(256, -1, np.int16)
    for k, c in enumerate(codes):
        lut[c] = k
    out = np.zeros((nbr, nbc, len(codes)), np.int64)
    with rasterio.open(label_path) as src:
        for br in range(nbr):
            h = min(block_px, grid.height - br * block_px)
            strip = src.read(1, window=Window(0, br * block_px, grid.width, h))
            k = lut[strip]
            cols = np.arange(grid.width) // block_px
            m = k >= 0
            bc = np.broadcast_to(cols, strip.shape)[m]
            np.add.at(out[br], (bc, k[m]), 1)
    return out


def block_aoi_fraction(aoi_mask: np.ndarray, block_px: int) -> np.ndarray:
    nbr = int(np.ceil(aoi_mask.shape[0] / block_px))
    nbc = int(np.ceil(aoi_mask.shape[1] / block_px))
    pad = np.zeros((nbr * block_px, nbc * block_px), np.float32)
    pad[: aoi_mask.shape[0], : aoi_mask.shape[1]] = aoi_mask
    return pad.reshape(nbr, block_px, nbc, block_px).mean(axis=(1, 3))


# ---------------------------------------------------------------------------
# assignment
# ---------------------------------------------------------------------------
def _objective(assign: np.ndarray, X: np.ndarray, tot: np.ndarray, targets: np.ndarray, w: np.ndarray) -> float:
    # share[s, j] = sum_{b in s} X[b, j] / tot[j]
    share = np.stack([X[assign == s].sum(0) for s in (1, 2, 3)]) / tot
    return float((w * (share - targets[:, None]) ** 2).sum())


def assign_blocks(X: np.ndarray, fractions: dict, n_iter: int, seed: int, weights: np.ndarray | None = None,
                  log=None) -> tuple[np.ndarray, float, float]:
    """Stratified block assignment by randomized local search.

    X: (n_blocks, n_targets) counts for blocks that contain labels.
    Returns (assignment in {1,2,3}, initial objective, final objective).
    """
    rng = np.random.default_rng(seed)
    n, m = X.shape
    targets = np.array([fractions["train"], fractions["val"], fractions["test"]], float)
    tot = np.maximum(X.sum(0).astype(float), 1.0)
    w = np.ones(m) if weights is None else weights
    # initial: random permutation cut by cumulative total-pixel share
    order = rng.permutation(n)
    cum = np.cumsum(X[order].sum(1)) / max(X.sum(), 1)
    assign = np.empty(n, np.int8)
    assign[order] = np.where(cum <= targets[0], 1, np.where(cum <= targets[0] + targets[1], 2, 3))
    sums = np.stack([X[assign == s].sum(0) for s in (1, 2, 3)]).astype(float)

    def obj(s):
        return float((w * (s / tot - targets[:, None]) ** 2).sum())

    cur = obj(sums)
    start = cur
    temp0 = cur * 0.05 + 1e-12
    for it in range(n_iter):
        temp = temp0 * (1 - it / n_iter)
        if rng.random() < 0.5:                        # move one block
            b = rng.integers(n)
            old = assign[b]
            new = rng.choice([s for s in (1, 2, 3) if s != old])
            cand = sums.copy()
            cand[old - 1] -= X[b]
            cand[new - 1] += X[b]
            val = obj(cand)
            if val < cur or rng.random() < np.exp(-(val - cur) / max(temp, 1e-15)):
                assign[b], sums, cur = new, cand, val
        else:                                         # swap two blocks of different partitions
            b1, b2 = rng.integers(n, size=2)
            if assign[b1] == assign[b2]:
                continue
            s1, s2 = assign[b1], assign[b2]
            cand = sums.copy()
            cand[s1 - 1] += X[b2] - X[b1]
            cand[s2 - 1] += X[b1] - X[b2]
            val = obj(cand)
            if val < cur or rng.random() < np.exp(-(val - cur) / max(temp, 1e-15)):
                assign[b1], assign[b2], sums, cur = s2, s1, cand, val
        if log and it and it % max(1, n_iter // 5) == 0:
            log.info(f"  assignment iter {it}: objective {cur:.5f}")
    return assign, start, cur


# ---------------------------------------------------------------------------
# rasters
# ---------------------------------------------------------------------------
def block_partition_raster(block_assign: np.ndarray, block_px: int, height: int, width: int) -> np.ndarray:
    """Expand a (n_block_rows, n_block_cols) partition array to pixels."""
    r = np.repeat(np.repeat(block_assign, block_px, axis=0), block_px, axis=1)
    return r[:height, :width].astype(np.uint8)


def apply_buffer(part: np.ndarray, half_px: int) -> np.ndarray:
    """Zero pixels within ``half_px`` (Chebyshev) of a pixel of another non-zero partition."""
    if half_px <= 0:
        return part
    out = part.copy()
    size = 2 * half_px + 1
    for s in (1, 2, 3):
        other = (part > 0) & (part != s)
        near_other = ndimage.maximum_filter(other.astype(np.uint8), size=size, mode="constant").astype(bool)
        out[(part == s) & near_other] = 0
    return out


def object_exclusion(part: np.ndarray, vector_id: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    """Keep each parcel's pixels only in its majority partition (ties -> lowest code).

    Returns (partition raster with excluded pixels set to 0, table of split parcels).
    """
    m = (vector_id > 0) & (part > 0)
    if not m.any():
        return part, pd.DataFrame(columns=["uid", "majority", "px_removed"])
    df = pd.DataFrame({"uid": vector_id[m], "p": part[m]})
    cnt = df.value_counts().rename("n").reset_index()
    multi = cnt.groupby("uid").p.nunique()
    multi = multi[multi > 1].index
    if len(multi) == 0:
        return part, pd.DataFrame(columns=["uid", "majority", "px_removed"])
    sub = cnt[cnt.uid.isin(multi)].sort_values(["uid", "n", "p"], ascending=[True, False, True])
    maj = sub.drop_duplicates("uid").set_index("uid").p
    removed = sub.groupby("uid").n.sum() - sub.drop_duplicates("uid").set_index("uid").n
    lut_uid = np.zeros(int(vector_id.max()) + 1, np.uint8)
    lut_uid[maj.index.to_numpy()] = maj.to_numpy()
    out = part.copy()
    mm = m & (lut_uid[vector_id] > 0) & (part != lut_uid[vector_id])
    out[mm] = 0
    tab = pd.DataFrame({"uid": maj.index, "majority": maj.values, "px_removed": removed.loc[maj.index].values})
    return out, tab


def window_sum(a: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """out[r, c] = sum(a[r+lo : r+hi+1, c+lo : c+hi+1]) with zero padding (exact, integral image)."""
    H, W = a.shape
    pad = max(-lo, hi, 0) + 1
    p = np.zeros((H + 2 * pad, W + 2 * pad), np.int32)
    p[pad:pad + H, pad:pad + W] = a
    S = np.zeros((p.shape[0] + 1, p.shape[1] + 1), np.int32)
    S[1:, 1:] = p.cumsum(0).cumsum(1)
    r = np.arange(H)[:, None] + pad
    c = np.arange(W)[None, :] + pad
    r0, r1, c0, c1 = r + lo, r + hi + 1, c + lo, c + hi + 1
    return S[r1, c1] - S[r0, c1] - S[r1, c0] + S[r0, c0]


def patch_offsets(patch: int) -> tuple[int, int]:
    """Footprint of a patch anchored at pixel r: rows [r - before, r + after] (8x8: -4..+3)."""
    before = patch // 2
    return -before, patch - before - 1


def patch_center_masks(part: np.ndarray, patch: int) -> dict[int, np.ndarray]:
    """Anchor pixels whose whole patch footprint lies inside one partition."""
    lo, hi = patch_offsets(patch)
    return {s: window_sum((part == s).astype(np.int32), lo, hi) == patch * patch for s in (1, 2, 3)}


def footprint_from_centers(centers: np.ndarray, patch: int) -> np.ndarray:
    """Pixels covered by at least one patch anchored at ``centers``.

    Pixel p is covered by anchor r iff r - before <= p <= r + after, i.e. r in [p - after, p + before].
    """
    lo, hi = patch_offsets(patch)
    return window_sum(centers.astype(np.int32), -hi, -lo) > 0


# ---------------------------------------------------------------------------
# spatial dependence diagnostic
# ---------------------------------------------------------------------------
def same_class_vs_distance(labels: np.ndarray, valid_codes, distances_px, n_pairs: int, seed: int) -> pd.DataFrame:
    """P(same class) for labelled pixel pairs at given lags (random directions).

    The lag at which P(same) approaches the random-pair baseline indicates the
    range of short-range spatial dependence of the reference labels.
    """
    rng = np.random.default_rng(seed)
    valid = np.isin(labels, valid_codes)
    rr, cc = np.nonzero(valid)
    base_idx = rng.integers(len(rr), size=n_pairs)
    r0, c0 = rr[base_idx], cc[base_idx]
    l0 = labels[r0, c0]
    rows = []
    # baseline: two random labelled pixels anywhere
    j = rng.integers(len(rr), size=n_pairs)
    baseline = float((labels[rr[j], cc[j]] == l0).mean())
    H, W = labels.shape
    for d in distances_px:
        th = rng.uniform(0, 2 * np.pi, n_pairs)
        r1 = np.round(r0 + d * np.sin(th)).astype(int)
        c1 = np.round(c0 + d * np.cos(th)).astype(int)
        ok = (r1 >= 0) & (r1 < H) & (c1 >= 0) & (c1 < W)
        ok[ok] &= valid[r1[ok], c1[ok]]
        same = labels[r1[ok], c1[ok]] == l0[ok]
        rows.append({"lag_px": d, "n_pairs": int(ok.sum()), "p_same": float(same.mean()) if ok.any() else np.nan})
    df = pd.DataFrame(rows)
    df["baseline_random"] = baseline
    return df


# ---------------------------------------------------------------------------
# season-independent object assignment
# ---------------------------------------------------------------------------
def parcel_fields(geoms, min_frac: float = 0.5) -> np.ndarray:
    """Cluster parcels that are the same physical field across years/cycles.

    Two parcels are linked when their intersection covers >= ``min_frac`` of the
    smaller one; connected components = fields. Returns a field id per parcel.
    """
    import shapely
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    geoms = np.asarray(geoms)
    tree = shapely.STRtree(geoms)
    a, b = tree.query(geoms, predicate="intersects")
    k = a < b
    a, b = a[k], b[k]
    inter = shapely.area(shapely.intersection(geoms[a], geoms[b], grid_size=0.01))
    amin = np.minimum(shapely.area(geoms[a]), shapely.area(geoms[b]))
    link = inter >= min_frac * np.maximum(amin, 1e-9)
    n = len(geoms)
    g = coo_matrix((np.ones(int(link.sum())), (a[link], b[link])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    return lab


def field_partition(rep_x, rep_y, field_id, block_assign, grid, block_px: int) -> np.ndarray:
    """Partition of each field = block partition at the representative point of its
    first member (deterministic). Returns an array indexed by field id."""
    br = ((grid.ymax - rep_y) // (block_px * grid.res)).astype(int)
    bc = ((rep_x - grid.xmin) // (block_px * grid.res)).astype(int)
    ok = (br >= 0) & (br < block_assign.shape[0]) & (bc >= 0) & (bc < block_assign.shape[1])
    p = np.zeros(len(rep_x), np.uint8)
    p[ok] = block_assign[br[ok], bc[ok]]
    first = pd.Series(np.arange(len(field_id))).groupby(field_id).min()
    out = np.zeros(int(field_id.max()) + 1, np.uint8)
    out[first.index.to_numpy()] = p[first.to_numpy()]
    return out


def object_exclusion_fixed(part: np.ndarray, vector_id: np.ndarray, uid_partition: np.ndarray) -> tuple[np.ndarray, int]:
    """Remove parcel pixels lying outside their parcel's (field's) assigned partition."""
    m = (vector_id > 0) & (part > 0)
    bad = m & (uid_partition[vector_id] != part)
    out = part.copy()
    out[bad] = 0
    return out, int(bad.sum())
