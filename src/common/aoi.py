"""Working AOI and analysis-grid construction.

The AOI derived from the reference vectors is only a preliminary working
boundary; it is not assumed to equal the Tha Chin basin. ``aoi.source`` in
project.yaml selects vector_extent | vector_hull | file.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pyogrio
import shapely
from pyproj import Transformer
from shapely.geometry import box

from .config import ensure_dir, resolve
from .geom import union_geoms
from .grid import Grid

AOI_PATH = "data/interim/aoi.gpkg"
GRID_PATH = "data/interim/grid.json"


def build_aoi(cfg: dict, vectors: gpd.GeoDataFrame | None = None) -> gpd.GeoDataFrame:
    a = cfg["project"]["aoi"]
    crs = cfg["project"]["grid"]["crs"]
    src = a["source"]
    if src == "file":
        if not a.get("file"):
            raise ValueError("aoi.source == 'file' but aoi.file is not set")
        g = gpd.read_file(resolve(a["file"])).to_crs(crs)
        geom = union_geoms(list(g.geometry.values))
    elif src == "vector_extent":
        vpath = resolve(cfg["data_sources"]["agricultural_vectors"]["path"])
        info = pyogrio.read_info(vpath)
        tr = Transformer.from_crs(info["crs"], crs, always_xy=True)
        geom = box(*tr.transform_bounds(*info["total_bounds"])).buffer(a["buffer_m"], join_style=2)
    elif src == "vector_hull":
        if vectors is None:
            raise ValueError("vector_hull requires the standardised vectors")
        import numpy as np
        from scipy.spatial import ConvexHull

        c = vectors.to_crs(crs).geometry.centroid
        xy = np.c_[c.x.to_numpy(), c.y.to_numpy()]
        geom = shapely.Polygon(xy[ConvexHull(xy).vertices]).buffer(a["buffer_m"])
    elif src == "surveyed_region":
        geom = surveyed_region(cfg, crs, a)
    else:
        raise ValueError(f"unknown aoi.source {src!r}")
    return gpd.GeoDataFrame({"name": ["working_aoi"], "source": [src]}, geometry=[geom], crs=crs)


def surveyed_region(cfg: dict, crs: str, a: dict):
    """Filled outline of the reference-parcel coverage.

    Parcel centroids are binned on a ``cell_m`` occupancy grid, morphologically
    closed (bridges gaps between villages/fields), holes filled, small
    fragments dropped, polygonised and buffered by ``buffer_m``.
    """
    import numpy as np
    import rasterio.features
    from rasterio.transform import from_origin
    from scipy import ndimage

    vpath = resolve(cfg["data_sources"]["agricultural_vectors"]["path"])
    pts = pyogrio.read_dataframe(vpath, columns=[], use_arrow=True).to_crs(crs).geometry.centroid
    x, y = pts.x.to_numpy(), pts.y.to_numpy()
    cell = float(a.get("cell_m", 1000))
    x0, y1 = np.floor(x.min() / cell) * cell - 5 * cell, np.ceil(y.max() / cell) * cell + 5 * cell
    w = int(np.ceil((x.max() - x0) / cell)) + 6
    h = int(np.ceil((y1 - y.min()) / cell)) + 6
    occ = np.zeros((h, w), bool)
    occ[((y1 - y) // cell).astype(int), ((x - x0) // cell).astype(int)] = True
    filled = ndimage.binary_fill_holes(ndimage.binary_closing(occ, iterations=int(a.get("closing_cells", 3))))
    lab, n = ndimage.label(filled)
    sizes = ndimage.sum(filled, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.flatnonzero(sizes >= a.get("min_component_cells", 25)))
    polys = [shapely.geometry.shape(g) for g, v in rasterio.features.shapes(
        keep.astype("uint8"), mask=keep, transform=from_origin(x0, y1, cell, cell)) if v]
    return union_geoms(polys).buffer(a["buffer_m"])


def get_aoi_and_grid(cfg: dict, rebuild: bool = False, vectors=None) -> tuple[gpd.GeoDataFrame, Grid]:
    aoi_p, grid_p = resolve(AOI_PATH), resolve(GRID_PATH)
    if aoi_p.exists() and grid_p.exists() and not rebuild:
        return gpd.read_file(aoi_p), Grid.load(grid_p)
    aoi = build_aoi(cfg, vectors)
    g = cfg["project"]["grid"]
    grid = Grid.from_bounds(aoi.total_bounds, g["crs"], g["resolution"], g["snap"])
    ensure_dir(Path(aoi_p).parent)
    aoi.to_file(aoi_p, driver="GPKG")
    grid.save(grid_p)
    return aoi, grid
