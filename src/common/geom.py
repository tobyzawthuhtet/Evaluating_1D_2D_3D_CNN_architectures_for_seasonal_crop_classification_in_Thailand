"""Geometry helpers.

shapely 2.0.4 in the `geoai_clean` env is compiled against NumPy 1.x while the
env has NumPy 2.2: every collection-creating call (union_all, unary_union,
multipoints, multipolygons) raises TypeError there. Pairwise ``shapely.union``
works, so unions are done as a balanced pairwise reduction.
"""
from __future__ import annotations

import shapely


def union_geoms(geoms):
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return shapely.Polygon()
    while len(geoms) > 1:
        nxt = [shapely.union(geoms[i], geoms[i + 1]) for i in range(0, len(geoms) - 1, 2)]
        if len(geoms) % 2:
            nxt.append(geoms[-1])
        geoms = nxt
    return geoms[0]
