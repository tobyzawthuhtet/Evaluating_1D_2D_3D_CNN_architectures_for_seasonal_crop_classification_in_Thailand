"""Software tests for weekly compositing helpers and temporal gap filling (synthetic data)."""
import numpy as np
import pandas as pd

from src.acquisition.scene_catalogue import assign_weeks
from src.common.seasons import season_instance
from src.features.temporal import butterworth, fill_linear
from src.preprocessing.weekly_composite import s2_indices

SEASONS = {"cool": {"start": "10-14", "end": "02-14", "crosses_year": True},
           "hot": {"start": "02-14", "end": "05-14", "crosses_year": False},
           "wet": {"start": "05-14", "end": "10-14", "crosses_year": False}}


def test_fill_linear_interior_and_edges():
    x = np.array([np.nan, 1.0, np.nan, 3.0, np.nan], np.float32)
    y, n = fill_linear(x)
    assert np.allclose(y, [1, 1, 2, 3, 3]) and n == 2


def test_fill_linear_causal_never_uses_future():
    x = np.array([np.nan, 1.0, np.nan, 3.0, np.nan], np.float32)
    y, _ = fill_linear(x, causal=True)
    assert np.allclose(y, [1, 1, 1, 3, 3])       # leading gap: first value; interior: forward fill
    # truncating the series must not change earlier filled values
    y3, _ = fill_linear(x[:3], causal=True)
    assert np.allclose(y3, y[:3])


def test_fill_linear_all_nan_stays_nan():
    y, n = fill_linear(np.full((2, 4), np.nan, np.float32))
    assert np.isnan(y).all() and (n == 0).all()


def test_butterworth_causal_is_prefix_stable():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 20)).astype(np.float32)
    full = butterworth(x, causal=True)
    part = butterworth(x[:, :10], causal=True)
    assert np.allclose(full[:, :10], part, atol=1e-5)
    assert np.allclose(butterworth(np.ones((1, 10)), causal=True), 1.0, atol=1e-5)


def test_s2_indices_known_values():
    blue, red, nir, n8a, swir = (np.array([v], np.float32) for v in (0.05, 0.05, 0.45, 0.45, 0.15))
    st, ok = s2_indices(blue, red, nir, n8a, swir)
    assert ok.all()
    assert np.isclose(st[0, 0], 0.8)                               # NDVI
    assert np.isclose(st[1, 0], 2.5 * 0.4 / (0.45 + 0.3 - 0.375 + 1))  # EVI
    assert np.isclose(st[2, 0], 1.5 * 0.4 / 1.0)                   # SAVI
    assert np.isclose(st[3, 0], 0.5)                               # NDWI (Gao)


def test_s2_indices_flags_bad_evi():
    v = lambda a: np.array([a], np.float32)
    _, ok = s2_indices(v(0.235), v(0.05), v(0.5), v(0.5), v(0.3))   # EVI denominator ~0 -> |EVI| >> 1
    assert not ok.any()


def test_week_assignment_half_open():
    inst = [season_instance("hot", 2023, SEASONS), season_instance("wet", 2023, SEASONS)]
    t = pd.Series(pd.to_datetime(["2023-02-14T03:00", "2023-02-20T23:59", "2023-02-21T00:01",
                                  "2023-05-13T23:00", "2023-05-14T01:00"], utc=True))
    w = assign_weeks(t, inst)
    assert list(w["instance"]) == ["hot_2023", "hot_2023", "hot_2023", "hot_2023", "wet_2023"]
    assert list(w["week"]) == [0, 0, 1, 12, 0]


def test_write_composite_roundtrip(tmp_path):
    import rasterio
    from src.common.grid import Grid
    from src.preprocessing.weekly_composite import write_composite

    g = Grid("EPSG:32647", 10.0, 600000.0, 1600000.0, 300, 200)
    data = np.random.default_rng(1).integers(-5000, 5000, (2, 200, 300)).astype(np.int16)
    out = tmp_path / "w00.tif"
    write_composite(out, g, data, ["a", "b"], {"k": 1}, local_tmp=str(tmp_path))
    with rasterio.open(out) as s:
        assert np.array_equal(s.read(), data) and s.descriptions == ("a", "b")
    assert not (tmp_path / "w00.part.tif").exists()


def test_publish_and_fetch_roundtrip(tmp_path):
    from src.common.safe_io import fetch, publish, sha256

    src = tmp_path / "a.bin"
    src.write_bytes(np.random.default_rng(0).bytes(1 << 20))
    h = publish(src, tmp_path / "nas" / "a.bin")
    assert h == sha256(tmp_path / "nas" / "a.bin") == (tmp_path / "nas" / "a.bin.sha256").read_text()
    got = fetch(tmp_path / "nas" / "a.bin", tmp_path / "local" / "a.bin")
    assert got.read_bytes() == src.read_bytes()
