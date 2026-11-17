"""Window-level rasterisation helpers for reference polygons."""
from __future__ import annotations

import numpy as np
import shapely
from rasterio import features
from rasterio.transform import Affine
from scipy import ndimage


def rasterize_values(geoms, values, shape, transform: Affine, dtype="int32", all_touched=False) -> np.ndarray:
    """Burn ``values`` (later geometries overwrite earlier ones)."""
    out = np.zeros(shape, dtype=dtype)
    if len(geoms) == 0:
        return out
    return features.rasterize(
        zip(geoms, values), out_shape=shape, transform=transform, fill=0,
        all_touched=all_touched, dtype=dtype,
    )


def rasterize_mask(geoms, shape, transform: Affine, all_touched=False) -> np.ndarray:
    if len(geoms) == 0:
        return np.zeros(shape, dtype=bool)
    return features.rasterize(((g, 1) for g in geoms), out_shape=shape, transform=transform,
                              fill=0, all_touched=all_touched, dtype="uint8").astype(bool)


def rasterize_class_presence(geoms, codes, class_codes, shape, transform) -> np.ndarray:
    """Boolean stack (n_classes, H, W): pixel centre covered by >=1 polygon of each class."""
    codes = np.asarray(codes)
    out = np.zeros((len(class_codes),) + tuple(shape), dtype=bool)
    for k, c in enumerate(class_codes):
        m = codes == c
        if m.any():
            out[k] = rasterize_mask(geoms[m], shape, transform)
    return out


def edge_pixels(id_raster: np.ndarray, radius: int) -> np.ndarray:
    """Pixels with a different ID (incl. 0) within ``radius`` px (square neighbourhood)."""
    if radius <= 0:
        return np.zeros(id_raster.shape, dtype=bool)
    size = 2 * radius + 1
    mx = ndimage.maximum_filter(id_raster, size=size, mode="nearest")
    mn = ndimage.minimum_filter(id_raster, size=size, mode="nearest")
    return (id_raster > 0) & ((mx != id_raster) | (mn != id_raster))


def homogeneous(cat: np.ndarray, radius: int) -> np.ndarray:
    """True where every pixel within ``radius`` px has the same category (erosion of each class)."""
    if radius <= 0:
        return np.ones(cat.shape, dtype=bool)
    size = 2 * radius + 1
    return ndimage.maximum_filter(cat, size=size, mode="nearest") == ndimage.minimum_filter(cat, size=size, mode="nearest")


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    return ndimage.maximum_filter(mask.astype(np.uint8), size=2 * radius + 1, mode="nearest").astype(bool)


def query_window(tree: shapely.STRtree, bounds) -> np.ndarray:
    return tree.query(shapely.box(*bounds))
