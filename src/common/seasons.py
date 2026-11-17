"""Season calendar.

Seasons are half-open date intervals [start, end) so that boundary dates are
never double counted: Feb 14 belongs to Hot (not Cool), May 14 to Wet,
Oct 14 to Cool. A season instance is named by the calendar year in which it
ends, e.g. ``cool_2023`` = [2022-10-14, 2023-02-14).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SEASON_ORDER = ("cool", "hot", "wet")


@dataclass(frozen=True)
class SeasonInstance:
    season: str
    year: int                 # calendar year in which the season ends
    start: pd.Timestamp       # inclusive, tz-aware UTC midnight
    end: pd.Timestamp         # exclusive

    @property
    def id(self) -> str:
        return f"{self.season}_{self.year}"

    @property
    def length_days(self) -> int:
        return int((self.end - self.start).days)

    @property
    def midpoint(self) -> pd.Timestamp:
        return self.start + (self.end - self.start) / 2

    def contains(self, ts) -> np.ndarray:
        ts = pd.to_datetime(ts, utc=True)
        return np.asarray((ts >= self.start) & (ts < self.end))

    def weekly_bins(self) -> pd.DatetimeIndex:
        """Left edges of 7-day bins anchored at the season start (last bin may be partial)."""
        return pd.date_range(self.start, self.end - pd.Timedelta(days=1), freq="7D", tz="UTC")


def season_instance(season: str, year: int, seasons_cfg: dict) -> SeasonInstance:
    s = seasons_cfg[season]
    sm, sd = map(int, s["start"].split("-"))
    em, ed = map(int, s["end"].split("-"))
    start_year = year - 1 if s.get("crosses_year") else year
    start = pd.Timestamp(year=start_year, month=sm, day=sd, tz="UTC")
    end = pd.Timestamp(year=year, month=em, day=ed, tz="UTC")
    if end <= start:
        raise ValueError(f"Season {season}_{year}: end {end} <= start {start}")
    return SeasonInstance(season, year, start, end)


def parse_instance_id(instance_id: str, seasons_cfg: dict) -> SeasonInstance:
    season, year = instance_id.split("_")
    return season_instance(season, int(year), seasons_cfg)


def instances_for_years(years, seasons_cfg: dict) -> list[SeasonInstance]:
    out = [season_instance(s, y, seasons_cfg) for y in years for s in SEASON_ORDER]
    return sorted(out, key=lambda si: si.start)


def overlap_days(a_start, a_end, b_start, b_end) -> np.ndarray:
    """Vectorised overlap length (days) of half-open intervals."""
    a_start = pd.to_datetime(a_start, utc=True)
    a_end = pd.to_datetime(a_end, utc=True)
    lo = np.maximum(a_start.values.astype("datetime64[D]"), np.datetime64(b_start.date()))
    hi = np.minimum(a_end.values.astype("datetime64[D]"), np.datetime64(b_end.date()))
    return np.clip((hi - lo).astype(int), 0, None)
