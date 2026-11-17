"""Tests for spatial partitioning (synthetic arrays, software tests only)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.sampling import spatial_split as sp


def test_window_sum_matches_bruteforce():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 2, (13, 17))
    out = sp.window_sum(a, -4, 3)
    for r, c in [(0, 0), (5, 7), (12, 16), (4, 4)]:
        ref = a[max(0, r - 4): r + 4, max(0, c - 4): c + 4].sum()
        assert out[r, c] == ref


def test_patch_centers_and_footprint_disjoint():
    part = np.zeros((60, 60), np.uint8)
    part[:, :30] = 1
    part[:, 30:] = 3
    part = sp.apply_buffer(part, 4)
    assert (part[:, 26:34] == 0).all() and (part[:, 25] == 1).all() and (part[:, 34] == 3).all()
    cm = sp.patch_center_masks(part, 8)
    # anchor at col 21 covers cols 17..24 (inside train); col 22 would reach col 25 (still train); 23 -> col 26 (buffer)
    assert cm[1][30, 21] and cm[1][30, 22] and not cm[1][30, 23]
    f1 = sp.footprint_from_centers(cm[1], 8)
    f3 = sp.footprint_from_centers(cm[3], 8)
    assert not (f1 & f3).any()
    assert not (f1 & (part != 1)).any()


def test_object_exclusion_majority():
    part = np.array([[1, 1, 3, 3, 3]], np.uint8)
    vid = np.array([[7, 7, 7, 0, 9]], np.int32)
    out, tab = sp.object_exclusion(part, vid)
    assert out.tolist() == [[1, 1, 0, 3, 3]]
    assert tab.uid.tolist() == [7] and tab.px_removed.tolist() == [1]


def test_assignment_hits_fractions():
    rng = np.random.default_rng(1)
    X = rng.integers(0, 100, (400, 5))
    a, j0, j1 = sp.assign_blocks(X, {"train": 0.7, "val": 0.15, "test": 0.15}, 4000, 0)
    share = np.stack([X[a == s].sum(0) for s in (1, 2, 3)]) / X.sum(0)
    assert j1 <= j0
    assert np.abs(share - np.array([[0.7], [0.15], [0.15]])).max() < 0.03


def test_fields_and_fixed_exclusion():
    from shapely.geometry import box
    g = [box(0, 0, 10, 10), box(0.5, 0, 10, 10), box(20, 0, 30, 10), box(9, 0, 21, 10)]
    f = sp.parcel_fields(g, 0.5)
    assert f[0] == f[1] and len({f[0], f[2], f[3]}) == 3       # small edge overlaps do not link fields
    part = np.array([[1, 1, 3, 3]], np.uint8)
    vid = np.array([[5, 5, 5, 6]], np.int32)
    lut = np.zeros(7, np.uint8)
    lut[5], lut[6] = 1, 3
    out, n = sp.object_exclusion_fixed(part, vid, lut)
    assert out.tolist() == [[1, 1, 0, 3]] and n == 1
