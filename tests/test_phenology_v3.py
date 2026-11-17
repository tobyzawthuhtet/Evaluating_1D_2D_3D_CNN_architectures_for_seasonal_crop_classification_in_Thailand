"""Software tests (synthetic NDVI profiles) for phenology v3 detection and DoY encoding."""
import numpy as np
import pytest

from src.common.config import load_config
from src.features.phenology_v3 import detect_one, encode

CFG = load_config()["preprocessing"]["phenology"]
D0 = float((np.datetime64("2023-05-14") - np.datetime64("1970-01-01")).astype(int))   # wet_2023 start


def run(values, days, s0=D0, s1=D0 + 153):
    return detect_one(np.asarray(days, float), np.asarray(values, np.float32), s0, s1, CFG)


def weekly(n, start=D0):
    return start + 3 + 7 * np.arange(n)


def test_full_cycle_inside_season():
    t = np.arange(22)
    v = 0.2 + 0.6 * np.exp(-((t - 10) ** 2) / 12)
    days, prov, ncy = run(v, weekly(22))
    assert np.isfinite(days).all() and (prov == 1).all() and ncy == 1
    assert days[0] < days[1] < days[2]


def test_continuity_greenup_in_previous_season():
    # cycle: rise during the previous season (13 weeks before D0), peak + decline in the current one
    t = np.arange(35)
    v = 0.2 + 0.6 * np.exp(-((t - 15) ** 2) / 20)          # peak 2 weeks into the season, green-up ~week -2
    days, prov, _ = run(v, weekly(35, D0 - 13 * 7))
    assert prov[0] == 2 and prov[1] == 1 and prov[2] == 1     # green-up taken from the previous season


def test_still_rising_gives_greenup_only():
    v = np.linspace(0.2, 0.8, 22)
    days, prov, _ = run(v, weekly(22))
    assert prov.tolist() == [1, 0, 0]


def test_flat_profile_nothing():
    days, prov, ncy = run(np.full(22, 0.35), weekly(22))
    assert (prov == 0).all() and np.isnan(days).all()


def test_two_cycles_not_merged_and_season_cycle_chosen():
    t = np.arange(40)
    v = 0.2 + 0.6 * np.exp(-((t - 8) ** 2) / 6) + 0.6 * np.exp(-((t - 28) ** 2) / 6)
    start = D0 - 18 * 7                       # first cycle in the previous season, second in the current
    days, prov, ncy = run(v, weekly(40, start))
    assert ncy >= 2
    assert (prov[1:] == 1).all()              # the current season's cycle: peak and senescence
    assert days[1] > D0                       # not the previous-season peak


def test_cloud_dip_is_filtered():
    t = np.arange(22)
    v = 0.2 + 0.6 * np.exp(-((t - 10) ** 2) / 12)
    clean, _, _ = run(v, weekly(22))
    v2 = v.copy()
    v2[10] = 0.05                             # one cloudy week at the peak
    noisy, prov, ncy = run(v2, weekly(22))
    assert ncy == 1 and abs(noisy[1] - clean[1]) <= 7


def test_encoding_sin_and_bools():
    jan1 = float((np.datetime64("2023-01-01") - np.datetime64("1970-01-01")).astype(int))
    apr2 = jan1 + 91
    f = encode(np.array([[jan1, apr2, np.nan]]))
    assert f.shape == (1, 6)
    assert f[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert f[0, 1] == pytest.approx(np.sin(2 * np.pi * 91 / 365), abs=1e-6)
    assert f[0, 2] == 0.0 and f[0, 3:].tolist() == [1.0, 1.0, 0.0]
    leap = float((np.datetime64("2024-12-31") - np.datetime64("1970-01-01")).astype(int))   # DOY 366, L=366
    assert encode(np.array([[leap, np.nan, np.nan]]))[0, 0] == pytest.approx(np.sin(2 * np.pi * 365 / 366), abs=1e-6)


def test_no_continuity_start_on_falling_limb():
    # crop past its peak when the season starts: no green-up, no peak (both before the season), senescence yes
    t = np.arange(22)
    v = 0.2 + 0.6 * np.exp(-((t + 2) ** 2) / 40)
    days, prov, _ = run(v, weekly(22))
    assert prov.tolist() == [0, 0, 1]
