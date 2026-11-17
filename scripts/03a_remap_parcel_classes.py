#!/usr/bin/env python
"""Stage 03a (7-class sister project) - recompute ``class_code`` of the standardised reference parcels with the
current ``labels.vector_class_map`` / ``include_unknown_crops``, leaving every other column (uid, geometry, dates)
untouched.

    python scripts/03a_remap_parcel_classes.py

data/interim/vectors/reference_parcels.parquet was copied from the 8-class project. Rebuilding it from the raw
vectors (03 --rebuild-parcels) could change geometries or uids, and with them the copied spatial split
(parcel_partition.parquet, per-instance split.tif); remapping only the class column keeps them valid. Same rule as
src/labels/harmonize_classes.py: crop_name -> vector_class_map, code 12 -> null when include_unknown_crops is false.
Writes the change table to outputs/reports/labels/class_remap_7class.csv. Run before scripts/03_harmonize_labels.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.common.config import ensure_dir, load_config, resolve

PARCELS = "data/interim/vectors/reference_parcels.parquet"


def main() -> None:
    lab = load_config()["labels"]
    p = resolve(PARCELS)
    t = pq.read_table(p)
    names = t.column("crop_name").to_pandas()
    old = t.column("class_code").to_pandas()
    unmapped = sorted(set(names) - set(lab["vector_class_map"]))
    if unmapped:
        raise ValueError(f"Crop names without an entry in labels.vector_class_map: {unmapped}")
    new = names.map(lab["vector_class_map"])
    if not lab.get("include_unknown_crops", True):
        new = new.where(new != 12)
    new = new.astype("Int16")
    tab = (pd.DataFrame({"crop_name": names, "old_class_code": old, "new_class_code": new})
           .value_counts(dropna=False).rename("n_records").reset_index()
           .sort_values(["new_class_code", "crop_name"]))
    rep = ensure_dir(Path(load_config()["project"]["paths"]["reports"]) / "labels")
    tab.to_csv(rep / "class_remap_7class.csv", index=False)
    print(tab.to_string(index=False))
    i = t.schema.get_field_index("class_code")
    arr = pa.array([int(v) if pd.notna(v) else None for v in new], type=t.schema.field(i).type)
    t = t.set_column(i, t.schema.field(i), arr)
    assert t.schema.metadata == pq.read_schema(p).metadata          # geo metadata kept
    part = p.with_suffix(".part.parquet")
    pq.write_table(t, part)
    part.rename(p)
    print(f"{p}: {int((old.fillna(-1).astype(int) != new.fillna(-1).astype(int)).sum()):,} records changed")


if __name__ == "__main__":
    main()
