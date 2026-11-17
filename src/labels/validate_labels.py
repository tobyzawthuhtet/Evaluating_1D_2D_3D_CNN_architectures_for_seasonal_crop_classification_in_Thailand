"""Automated consistency checks on harmonised label rasters."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from ..common.grid import Grid


def validate_season(out_dir: Path, grid: Grid, vectors: pd.DataFrame, lab: dict, allowed_codes, tile: int = 4096) -> dict:
    """Return {check_name: {"passed": bool, "detail": ...}}."""
    out_dir = Path(out_dir)
    srcc = lab["source_codes"]
    EX = lab["exclude_code"]
    code_by_uid = np.zeros(int(vectors["uid"].max()) + 1, np.int16)
    code_by_uid[vectors["uid"].to_numpy()] = vectors["class_code"].fillna(-1).to_numpy(np.int16)
    allowed = set(allowed_codes) | {0, EX}
    viol = {k: 0 for k in ["bad_codes", "esri_over_vector", "esri_with_vector_id", "vector_label_mismatch",
                           "vector_label_vs_record_class", "excluded_without_source3", "source_without_label",
                           "confidence_out_of_range", "missing_planting_date"]}
    seen_codes = set()
    names = ["labels", "vector_class", "label_source", "label_confidence", "vector_id", "planting_date"]
    srcs = {n: rasterio.open(out_dir / f"{n}.tif") for n in names}
    try:
        for core, _ in grid.windows(tile):
            a = {n: s.read(1, window=core) for n, s in srcs.items()}
            L, S, V = a["labels"], a["label_source"], a["vector_id"]
            seen_codes |= set(np.unique(L).tolist())
            viol["bad_codes"] += int((~np.isin(L, list(allowed))).sum())
            esri = S == srcc["esri"]
            viol["esri_over_vector"] += int((esri & (a["vector_class"] > 0)).sum())
            viol["esri_with_vector_id"] += int((esri & (V > 0)).sum())
            vec = S == srcc["vector"]
            viol["vector_label_mismatch"] += int((vec & (L != a["vector_class"])).sum())
            viol["vector_label_vs_record_class"] += int((vec & (L != code_by_uid[V])).sum())
            viol["excluded_without_source3"] += int(((L == EX) & (S != srcc["excluded"])).sum())
            viol["source_without_label"] += int((np.isin(S, [srcc["vector"], srcc["esri"]]) & ((L == 0) | (L == EX))).sum())
            viol["confidence_out_of_range"] += int((a["label_confidence"] > 100).sum())
            viol["missing_planting_date"] += int((vec & (a["planting_date"] < 0)).sum())
    finally:
        for s in srcs.values():
            s.close()
    res = {k: {"passed": v == 0, "violations": v} for k, v in viol.items()}
    res["codes_present"] = {"passed": seen_codes <= allowed, "detail": sorted(seen_codes)}
    return res
