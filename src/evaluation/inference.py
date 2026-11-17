"""Sliding-window inference over a cube window, and the two required map products.

Every pixel of the window is the anchor of its own 8 x 8 patch (stride 1), so
patch models and pixel models predict the same target pixel. The window is
read with a 4/3-pixel halo; pixels whose footprint leaves the grid are nodata.

Maps per sample region (brief Part 20):
1. ``original``         argmax over all classes (Unknown Crops allowed);
2. ``crop_constrained`` where the original is Unknown Crops, the most likely
   of the other CROP classes (Cassava, Corn, Paddy, Sugarcane) instead - i.e.
   the highest-probability crop class once Unknown Crops is removed.
Also exported: max probability, margin (top1 - top2) as an uncertainty
diagnostic, and the valid-data mask (pixels with >= 1 observation per sensor).
"""
from __future__ import annotations

import numpy as np


def crop_constrained(probs: np.ndarray, class_codes: list[int], unknown_code: int = 12,
                     crop_codes=(1, 2, 3, 4)) -> tuple[np.ndarray, np.ndarray]:
    """probs (N, K) -> (original codes, crop-constrained codes)."""
    codes = np.asarray(class_codes)
    orig = codes[probs.argmax(1)]
    crop_idx = [class_codes.index(c) for c in crop_codes]
    best_crop = codes[np.asarray(crop_idx)[probs[:, crop_idx].argmax(1)]]
    cons = np.where(orig == unknown_code, best_crop, orig)
    return orig, cons


def margin(probs: np.ndarray) -> np.ndarray:
    s = np.sort(probs, axis=1)
    return s[:, -1] - s[:, -2]


def window_anchors(r0: int, c0: int, h: int, w: int, H: int, W: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All pixels of a window as anchors; ``ok`` = footprint inside the grid."""
    rr, cc = np.mgrid[r0:r0 + h, c0:c0 + w]
    ok = (rr >= 4) & (rr < H - 3) & (cc >= 4) & (cc < W - 3)
    return rr.ravel(), cc.ravel(), ok.ravel()
