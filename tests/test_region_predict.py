"""Region inference = training preprocessing (synthetic data; software tests only)."""
import numpy as np

from src.evaluation.inference import crop_constrained
from src.evaluation.region_predict import HALO, iter_patches, patch_mean_ndvi_window, preprocess_window
from src.features.patches import NODATA, fill_and_smooth, to_physical
from src.features.phenology_v3 import patch_series

SMOOTH = {"method": "butterworth", "order": 2, "cutoff_cycles_per_step": 0.25, "mode": "zero_phase"}


def _raw(T=10, n=20, seed=0, gaps=0.3):
    rng = np.random.default_rng(seed)
    x = rng.integers(-2000, 9000, (T, 6, n, n)).astype(np.int16)
    x[rng.random(x.shape) < gaps] = NODATA
    x[:, :, 3, 5] = NODATA                       # a never-observed pixel
    return x


def _training_path(raw, stats, i, j):
    """What the training cache holds for the patch anchored at window pixel (i, j) (halo coordinates)."""
    p = raw[:, :, i - 4:i + 4, j - 4:j + 4][None]
    x = fill_and_smooth(to_physical(p, list(range(6))), SMOOTH).astype(np.float16).astype(np.float32)
    m = np.asarray(stats["mean"], np.float32)[None, None, :, None, None]
    s = np.asarray(stats["std"], np.float32)[None, None, :, None, None]
    return np.nan_to_num((x - m) / s, nan=0.0).astype(np.float16)[0]


def test_window_preprocessing_then_patches_equals_patch_preprocessing():
    raw = _raw()
    stats = {"mean": [0.3, 0.2, 0.25, -0.1, -12.0, -18.0], "std": [0.2, 0.15, 0.18, 0.2, 4.0, 5.0]}
    z = preprocess_window(raw, stats, SMOOTH)
    size = raw.shape[2] - 2 * HALO
    got = dict(zip(*next(iter_patches(z, size, batch=size * size))))
    for (a, b) in [(0, 0), (3, 7), (size - 1, size - 1), (5, 2)]:
        ref = _training_path(raw, stats, a + HALO, b + HALO)
        np.testing.assert_array_equal(got[a * size + b], ref)


def test_patch_mean_ndvi_equals_patch_series():
    raw = _raw(gaps=0.6)
    nd = raw[:, 0]
    pm = patch_mean_ndvi_window(nd)
    size = raw.shape[2] - 2 * HALO
    T = raw.shape[0]
    for (a, b) in [(0, 0), (2, 9), (size - 1, 0)]:
        r, c = a + HALO, b + HALO
        _, v = patch_series(nd[None, :, r - 4:r + 4, c - 4:c + 4], np.full((1, T), -1), list(range(0, 7 * T, 7)),
                            np.zeros(1))
        np.testing.assert_array_equal(pm[:, a, b], v[0])


def test_crop_constrained_changes_only_unknown():
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.ones(8), 5000)
    codes = [1, 2, 3, 4, 5, 6, 11, 12]
    o, c = crop_constrained(p, codes)
    assert (c != 12).all()
    np.testing.assert_array_equal(o[o != 12], c[o != 12])
    assert np.isin(c[o == 12], [1, 2, 3, 4]).all()
