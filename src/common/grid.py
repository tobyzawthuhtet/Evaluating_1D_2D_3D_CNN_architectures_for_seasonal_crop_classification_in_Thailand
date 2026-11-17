"""Common 10 m analysis grid and windowed tiling helpers."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine
from rasterio.windows import Window


@dataclass
class Grid:
    crs: str
    res: float
    xmin: float
    ymax: float
    width: int
    height: int

    @property
    def transform(self) -> Affine:
        return Affine(self.res, 0.0, self.xmin, 0.0, -self.res, self.ymax)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (self.xmin, self.ymax - self.height * self.res, self.xmin + self.width * self.res, self.ymax)

    @property
    def rio_crs(self) -> CRS:
        return CRS.from_user_input(self.crs)

    @classmethod
    def from_bounds(cls, bounds, crs: str, res: float, snap: float) -> "Grid":
        xmin, ymin, xmax, ymax = bounds
        xmin = math.floor(xmin / snap) * snap
        ymin = math.floor(ymin / snap) * snap
        xmax = math.ceil(xmax / snap) * snap
        ymax = math.ceil(ymax / snap) * snap
        return cls(crs, res, xmin, ymax, int(round((xmax - xmin) / res)), int(round((ymax - ymin) / res)))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Grid":
        return cls(**json.loads(Path(path).read_text()))

    def windows(self, tile: int, halo: int = 0) -> Iterator[tuple[Window, Window]]:
        """Yield (core_window, padded_window) pairs covering the grid.

        ``padded_window`` extends the core by ``halo`` pixels (clipped to the grid)
        for neighbourhood operations; results are cropped back to ``core_window``.
        """
        for r0 in range(0, self.height, tile):
            for c0 in range(0, self.width, tile):
                core = Window(c0, r0, min(tile, self.width - c0), min(tile, self.height - r0))
                pr0, pc0 = max(0, r0 - halo), max(0, c0 - halo)
                pr1 = min(self.height, r0 + core.height + halo)
                pc1 = min(self.width, c0 + core.width + halo)
                yield core, Window(pc0, pr0, pc1 - pc0, pr1 - pr0)

    def window_transform(self, win: Window) -> Affine:
        return rasterio.windows.transform(win, self.transform)

    def window_bounds(self, win: Window):
        return rasterio.windows.bounds(win, self.transform)

    def profile(self, dtype: str, count: int = 1, nodata=None, **kw) -> dict:
        p = {
            "driver": "GTiff", "dtype": dtype, "count": count, "crs": self.rio_crs,
            "transform": self.transform, "width": self.width, "height": self.height,
            "nodata": nodata, "tiled": True, "blockxsize": 512, "blockysize": 512,
            "compress": "deflate", "BIGTIFF": "IF_SAFER",
        }
        if np.dtype(dtype).kind == "f":
            p["predictor"] = 3
        p.update(kw)
        return p


def crop(arr: np.ndarray, core: Window, padded: Window) -> np.ndarray:
    """Crop an array computed on ``padded`` back to ``core``."""
    r = int(core.row_off - padded.row_off)
    c = int(core.col_off - padded.col_off)
    return arr[..., r : r + int(core.height), c : c + int(core.width)]


def verify_readable(path) -> int:
    """Decode every block of every band; return the number of unreadable blocks.

    Guards against silent write corruption on the network filesystem (observed
    once: a deflate block with a bad checksum in a freshly written GeoTIFF).
    """
    bad = 0
    with rasterio.open(path) as s:
        for b in range(1, s.count + 1):
            for _, w in s.block_windows(b):
                try:
                    s.read(b, window=w)
                except Exception:
                    bad += 1
    return bad
