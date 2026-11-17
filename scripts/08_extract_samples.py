#!/usr/bin/env python
"""Stage 08 - full sample extraction (patch anchors -> raw 8x8xTx6 patches) per season model.

Per season (instances of all crop years pooled, CONFIRMED):
1. candidate anchors per instance (src/sampling/patch_index.py: model class, not a parcel boundary,
   footprint inside one partition, purity >= min_label_purity);
2. selection per (partition, class): caps ``max_samples_per_class`` per season model, split evenly
   over its instances, <= ``max_pixels_per_parcel`` per survey parcel, 30 % spare candidates;
3. extraction of train / val / test patches from the verified cubes (one read per cube chunk);
4. per-sensor missing-data limits (S2 <= 0.9, S1 <= 0.3), then the final caps.

Large arrays are built on local disk (configs project.compute.local_scratch) and then
published to the NAS with a SHA-256 check (src/common/safe_io.py); the local copy is kept
for training on this machine.

Outputs (data/processed/samples/, mirrored in <local_scratch>/samples/):
  <season>_<split>_raw.npy        int16 (N, T, 6, 8, 8), -32768 = gap
  <season>_<split>_index.parquet  sample_id, instance, row, col, code, partition, block_id, vector_id, purity, missing_s2/s1
  <season>_meta.json              week grid, class list, counts, settings
The TEST arrays are written here but only read by the final evaluation step (stage 11).

``sampling.train_min_spacing_px`` > 0: TRAIN anchors are drawn >= that many px apart (all classes; 8 = no
shared pixel between training patches) from the full eligible pool (src/sampling/patch_index.py).
--train-only: rebuild the TRAIN split only and keep the published val / test files of the season unchanged
(7-class stride-8 restart, 2026-10-24: val / test stay the complete stride-1 sets).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import zarr

from src.common.config import ensure_dir, load_config, resolve
from src.common.logging_utils import get_logger
from src.common.progress import Progress
from src.common.safe_io import local_scratch, publish
from src.features.patches import extract_patches
from src.labels.harmonize_classes import class_tables
from src.sampling.patch_index import build_candidates, select_samples

OUT = "data/processed/samples"
SPLITS = ("train", "val", "test")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seasons", nargs="+", default=["cool", "hot", "wet"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--train-only", action="store_true", help="rebuild TRAIN only, keep the published val / test files")
    args = ap.parse_args()

    cfg = load_config()
    log = get_logger("08_extract_samples")
    sc = cfg["experiments"]["sampling"]
    classes = class_tables(cfg["labels"])     # honours include_unknown_crops (7-class: no Unknown Crops output)
    codes, names = classes.code.tolist(), classes.name.tolist()
    spacing = int(sc.get("train_min_spacing_px") or 0)
    splits = ("train",) if args.train_only else SPLITS
    out = ensure_dir(OUT)                     # NAS (published, checksummed)
    work = local_scratch() / "samples"        # local disk (all array writes happen here)
    work.mkdir(parents=True, exist_ok=True)
    insts_all = cfg["experiments"]["study"]["season_instances"]
    prog = Progress("samples", len(args.seasons) * 3, group="Sampling")
    for season in args.seasons:
        if (out / f"{season}_meta.json").exists() and not args.force:
            log.info(f"{season}: samples exist, skipped")
            prog.step(season, 3)
            continue
        insts = [i for i in insts_all if i.startswith(season)]
        if args.train_only:
            kept = [out / f"{season}_{sp}_{k}" for sp in SPLITS if sp not in splits for k in ("raw.npy", "index.parquet")]
            missing = [str(f) for f in kept if not f.exists() or not Path(str(f) + ".sha256").exists()]
            if missing:
                raise FileNotFoundError(f"--train-only needs the published val / test files: {missing}")
        caps_inst = {k: max(1, v // len(insts)) for k, v in sc["max_samples_per_class"].items()}
        parts = {s: [] for s in splits}
        week_grid = None
        for iid in insts:
            t0 = time.time()
            cp = out / f"candidates_{iid}.parquet"
            cand = pd.read_parquet(cp) if cp.exists() else build_candidates(
                iid, codes, min_purity=sc["min_label_purity"], max_per_class_block=600, workers=12,
                train_spacing=spacing)
            cand.to_parquet(cp)
            cand = cand[(cand.purity >= sc["min_label_purity"]) & cand.partition.isin(splits)]
            sel = select_samples(cand, caps_inst, sc["max_pixels_per_parcel"], seed=42)
            log.info(f"{iid}: {len(cand):,} candidates -> {len(sel):,} selected ({time.time() - t0:.0f}s)")
            prog.item(iid, "running", stage="extract")
            t0 = time.time()
            tmp = work / f"_tmp_{iid}.npy"
            idx = extract_patches(sel, iid, tmp, workers=args.workers)
            X = np.load(tmp, mmap_mode="r")
            ok = (idx.missing_s2 <= sc["max_missing_fraction_s2"]) & (idx.missing_s1 <= sc["max_missing_fraction_s1"])
            log.info(f"{iid}: extracted {len(idx):,} patches in {time.time() - t0:.0f}s; "
                     f"{int((~ok).sum()):,} dropped by missing-data limits")
            idx = idx[ok]
            for split in splits:
                s = idx[idx.partition == split]
                s = pd.concat([g.head(caps_inst[split]) for _, g in s.groupby("code")])
                parts[split].append((iid, s, tmp))
            g = zarr.open_group(str(resolve(f"data/processed/cubes/{iid}.zarr")), "r")
            wg = {"week_offset_days": g.attrs["week_offset_days"], "season_start": g.attrs["season_start"],
                  "season_end": g.attrs["season_end"], "T": g["data"].shape[0]}
            if week_grid is None:
                week_grid = wg
            assert wg["week_offset_days"] == week_grid["week_offset_days"], "pooled years must share the week grid"
            prog.step(iid)
        counts = {sp: pd.read_parquet(out / f"{season}_{sp}_index.parquet").groupby("code").size()
                  .rename(index=dict(zip(codes, names))).to_dict() for sp in SPLITS if sp not in splits}
        for split in splits:
            n = sum(len(s) for _, s, _ in parts[split])
            dst = np.lib.format.open_memmap(str(work / f"{season}_{split}_raw.npy"), mode="w+", dtype=np.int16,
                                            shape=(n, week_grid["T"], 6, 8, 8))
            frames, k = [], 0
            for iid, s, tmp in parts[split]:
                X = np.load(tmp, mmap_mode="r")
                rows = s.row_in_array.to_numpy()
                for a in range(0, len(rows), 20000):          # copy in chunks
                    dst[k + a:k + a + len(rows[a:a + 20000])] = X[rows[a:a + 20000]]
                frames.append(s.drop(columns="row_in_array"))
                k += len(rows)
            dst.flush()
            index = pd.concat(frames, ignore_index=True)
            index.to_parquet(work / f"{season}_{split}_index.parquet")
            counts[split] = index.groupby("code").size().rename(index=dict(zip(codes, names))).to_dict()
            log.info(f"{season} {split}: {n:,} samples {counts[split]}")
        for iid in insts:
            (work / f"_tmp_{iid}.npy").unlink(missing_ok=True)
        season_days = (pd.Timestamp(week_grid["season_end"]) - pd.Timestamp(week_grid["season_start"])).days
        (work / f"{season}_meta.json").write_text(json.dumps({
            "season": season, "instances": insts, "class_codes": codes, "class_names": names, "T": week_grid["T"],
            "week_offset_days": week_grid["week_offset_days"], "season_days": season_days, "counts": counts,
            "sampling": sc, "caps_per_instance": caps_inst,
            "rebuilt_splits": list(splits)}, indent=1))
        for split in splits:                    # publish to the NAS with checksum verification
            for name in (f"{season}_{split}_raw.npy", f"{season}_{split}_index.parquet"):
                t0 = time.time()
                h = publish(work / name, out / name)
                log.info(f"published {name} ({(work / name).stat().st_size / 1e9:.2f} GB, sha256 {h[:12]}) in {time.time() - t0:.0f}s")
        publish(work / f"{season}_meta.json", out / f"{season}_meta.json")   # last: marks the season complete
    prog.finish()


if __name__ == "__main__":
    main()
