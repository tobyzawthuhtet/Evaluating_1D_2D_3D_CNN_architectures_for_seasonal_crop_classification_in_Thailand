"""Unit tests for season calendar, eligibility and label fusion (synthetic data, software tests only)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from shapely.geometry import box

from src.common.config import load_config
from src.common.grid import Grid
from src.common.seasons import overlap_days, parse_instance_id, season_instance
from src.labels import rasterize_labels as rz
from src.labels.harmonize_classes import season_eligibility
from src.labels.merge_labels import esri_year_for, merge_season
from src.labels.validate_labels import validate_season

CFG = load_config()
LAB = CFG["labels"]


def test_season_boundaries_half_open():
    cool = season_instance("cool", 2023, LAB["seasons"])
    hot = season_instance("hot", 2023, LAB["seasons"])
    wet = season_instance("wet", 2023, LAB["seasons"])
    assert str(cool.start.date()) == "2022-10-14" and str(cool.end.date()) == "2023-02-14"
    assert cool.end == hot.start and hot.end == wet.start
    feb14 = pd.Timestamp("2023-02-14", tz="UTC")
    assert not cool.contains([feb14])[0] and hot.contains([feb14])[0]
    assert cool.length_days + hot.length_days + wet.length_days == 365 - 0  # Oct14->Oct14
    assert len(cool.weekly_bins()) == 18 and len(hot.weekly_bins()) == 13 and len(wet.weekly_bins()) == 22


def test_overlap_days():
    si = parse_instance_id("hot_2023", LAB["seasons"])
    ov = overlap_days(pd.Series(["2023-01-01", "2023-03-01", "2023-06-01"]),
                      pd.Series(["2023-02-20", "2023-04-01", "2023-09-01"]), si.start, si.end)
    assert ov.tolist() == [6, 31, 0]


def _parcels(rows):
    gdf = gpd.GeoDataFrame(rows, geometry=[r.pop("geom") for r in rows], crs="EPSG:32647")
    gdf["plant_date"] = pd.to_datetime(gdf.plant_date)
    gdf["harvest_date"] = pd.to_datetime(gdf.harvest_date)
    gdf["cycle_days"] = (gdf.harvest_date - gdf.plant_date).dt.days
    gdf["dates_valid"] = True
    gdf["uid"] = np.arange(1, len(gdf) + 1, dtype=np.int32)
    gdf["source_id"] = gdf.uid.astype(str)
    gdf["class_code"] = gdf.crop_name.map(LAB["vector_class_map"]).astype("Int16")
    gdf["area_m2"] = gdf.area
    return gdf


def test_eligibility_short_and_long_crops():
    si = parse_instance_id("wet_2023", LAB["seasons"])
    g = _parcels([
        {"crop_name": "Paddy", "plant_date": "2023-06-01", "harvest_date": "2023-09-20", "crop_year": 2023, "geom": box(0, 0, 1, 1)},
        {"crop_name": "Paddy", "plant_date": "2023-01-01", "harvest_date": "2023-05-01", "crop_year": 2023, "geom": box(0, 0, 1, 1)},
        {"crop_name": "Factory Cassava", "plant_date": "2023-04-01", "harvest_date": "2024-03-01", "crop_year": 2023, "geom": box(0, 0, 1, 1)},
        {"crop_name": "Paddy", "plant_date": "2023-09-10", "harvest_date": "2023-12-30", "crop_year": 2023, "geom": box(0, 0, 1, 1)},
    ])
    ok, _ = season_eligibility(g, si, LAB)
    assert ok.tolist() == [True, False, True, False]


def test_edge_and_homogeneous():
    ids = np.zeros((7, 7), np.int32)
    ids[1:6, 1:6] = 5
    e = rz.edge_pixels(ids, 1)
    assert e[1, 1] and not e[3, 3] and not e[0, 0]
    cat = np.ones((5, 5), np.uint8)
    cat[0, 0] = 2
    h = rz.homogeneous(cat, 1)
    assert not h[1, 1] and h[3, 3]


@pytest.fixture()
def synthetic(tmp_path):
    # 60 x 60 px grid @10 m; ESRI: left half Crops, right half Water, row band of Built
    grid = Grid("EPSG:32647", 10.0, 600000.0, 1600600.0, 60, 60)
    esri = np.full((60, 60), 5, np.uint8)
    esri[:, 30:] = 1
    esri[50:, :] = 7
    p = tmp_path / "esri.tif"
    with rasterio.open(p, "w", **grid.profile("uint8", nodata=0)) as d:
        d.write(esri, 1)
    x0, y1 = grid.xmin, grid.ymax
    parcels = _parcels([
        # paddy in wet season, interior of crops region
        {"crop_name": "Paddy", "plant_date": "2023-06-01", "harvest_date": "2023-09-20", "crop_year": 2023,
         "geom": box(x0 + 50, y1 - 200, x0 + 200, y1 - 50)},
        # cassava overlapping the paddy with a different class -> conflict on overlap
        {"crop_name": "Factory Cassava", "plant_date": "2023-04-01", "harvest_date": "2024-03-01", "crop_year": 2023,
         "geom": box(x0 + 150, y1 - 200, x0 + 250, y1 - 50)},
        # paddy on ESRI water -> vector/ESRI conflict
        {"crop_name": "Paddy", "plant_date": "2023-06-01", "harvest_date": "2023-09-20", "crop_year": 2023,
         "geom": box(x0 + 400, y1 - 200, x0 + 500, y1 - 100)},
        # dry-season paddy (not in wet season) -> off-season, excluded
        {"crop_name": "Paddy", "plant_date": "2023-01-01", "harvest_date": "2023-04-20", "crop_year": 2023,
         "geom": box(x0 + 50, y1 - 400, x0 + 200, y1 - 300)},
    ])
    return grid, p, parcels


def test_merge_priorities(synthetic, tmp_path):
    grid, esri_path, parcels = synthetic
    si = parse_instance_id("wet_2023", LAB["seasons"])
    out = tmp_path / "wet_2023"
    merge_season(si, parcels, grid, esri_path, 2023, False, LAB, out, tile=32, n_workers=2)
    rd = lambda n: rasterio.open(out / f"{n}.tif").read(1)
    L, S, F, V = rd("labels"), rd("label_source"), rd("conflict_flag"), rd("vector_id")
    bits = LAB["conflict_bits"]
    # paddy interior (row 10, col 10) -> Paddy from vector
    assert L[10, 10] == 3 and S[10, 10] == 1 and V[10, 10] == 1
    # paddy/cassava overlap (cols 15-19) -> excluded multi-class conflict
    assert L[10, 17] == 255 and F[10, 17] & bits["multi_record_class_conflict"]
    # cassava-only part -> Cassava
    assert L[10, 22] == 1
    # paddy on ESRI water -> excluded vector/ESRI conflict, never relabelled as water
    assert L[15, 45] == 255 and F[15, 45] & bits["vector_vs_esri"]
    # off-season parcel -> excluded, not Unknown Crops
    assert L[35, 10] == 255 and F[35, 10] & bits["parcel_not_in_season"]
    # far from parcels: ESRI Crops -> Unknown Crops (12), Water -> 5, Built -> 11
    assert L[40, 27] == 12 and S[40, 27] == 2
    assert L[40, 55] == 5
    assert L[57, 10] == 11
    # ESRI never inside / adjacent to a parcel footprint
    assert not ((S == 2) & (V > 0)).any()
    checks = validate_season(out, grid, parcels, LAB, [c["code"] for c in LAB["classes"]], tile=32)
    assert all(v["passed"] for v in checks.values()), checks


def test_esri_year_rule():
    si = parse_instance_id("cool_2023", LAB["seasons"])
    assert esri_year_for(si, [2021, 2022, 2023]) == (2022, False)
    assert esri_year_for(parse_instance_id("wet_2024", LAB["seasons"]), [2022, 2023]) == (2023, True)
