"""Execute one RunSpec end to end: build inputs -> train -> evaluate on VALIDATION.

Used by the notebooks (dry runs) and, later, by the experiment scripts. Test-set
evaluation is a separate, explicit step after model selection and is not done here.

Data layout expected (written by notebook 04 / the sampling script):
    <data_dir>/<season>_<split>_raw.npy        int16 (N, T, 6, 8, 8)
    <data_dir>/<season>_<split>_index.parquet  anchors (instance, row, col, code, ...)
    <data_dir>/<season>_meta.json              week offsets, season length, class list
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..evaluation.metrics import classification_metrics, flat_metrics
from ..features.patches import SampleBuilder, fill_and_smooth, to_physical
from ..features.phenology import STAGES, phenology_features, week_positions
from ..models.networks import INPUT_KIND, build_model, n_params
from .experiments import RunSpec


class SeasonData:
    def __init__(self, data_dir: str | Path, season: str):
        self.dir = Path(data_dir)
        self.season = season
        self.meta = json.loads((self.dir / f"{season}_meta.json").read_text())
        self.class_codes = self.meta["class_codes"]
        self.class_names = self.meta["class_names"]
        self._raw, self._idx = {}, {}

    def raw(self, split):
        if split not in self._raw:
            self._raw[split] = np.load(self.dir / f"{self.season}_{split}_raw.npy", mmap_mode="r")
        return self._raw[split]

    def index(self, split):
        if split not in self._idx:
            self._idx[split] = pd.read_parquet(self.dir / f"{self.season}_{split}_index.parquet")
        return self._idx[split]

    def labels(self, split):
        lut = {c: i for i, c in enumerate(self.class_codes)}
        return self.index(split)["code"].map(lut).to_numpy(np.int64)

    def doy(self, split, spec: RunSpec, smoothing):
        """Phenology values + masks for the requested stages (others zeroed out, mask 0)."""
        from ..features.phenology import patch_mean_ndvi

        raw = np.asarray(self.raw(split)[:, :spec.T_use, 0:1])                # NDVI of the 8x8 footprint
        ndvi = patch_mean_ndvi(fill_and_smooth(to_physical(raw, [0]), smoothing)[:, :, 0])
        pos = week_positions(self.meta["week_offset_days"], self.meta["season_days"], spec.T_use)
        val, ok = phenology_features(ndvi, pos)
        keep = np.array([s in spec.doy_stages for s in STAGES], np.float32)
        return np.concatenate([np.where(keep > 0, val, -1.0), ok * keep], 1).astype(np.float32)


def build_inputs(data: SeasonData, spec: RunSpec, smoothing: dict | None, splits=("train", "val")) -> dict:
    sb = SampleBuilder(spec.T_use, list(spec.bands), smoothing).fit(np.asarray(data.raw("train")))
    kind = INPUT_KIND[spec.model]
    out = {"builder": sb, "kind": kind}
    for sp in splits:
        x, info = sb.transform(np.asarray(data.raw(sp)))
        out[sp] = {"X": SampleBuilder.shape_for(x, kind), "y": data.labels(sp), "info": info,
                   "doy": data.doy(sp, spec, smoothing) if spec.model == "cnn3d_doy" else None}
    return out


def run_one(spec: RunSpec, data: SeasonData, cfg: dict, out_dir: str | Path, dry_run: bool = True,
            max_epochs: int | None = None, max_batches: int | None = None, log=print) -> dict:
    """Train + validate one run, tracked in MLflow / TensorBoard. Returns a result row."""
    import mlflow

    from .tracking import init_mlflow, start_run
    from .trainer import fit, make_loader, predict

    t0 = time.time()
    smoothing = {**cfg["preprocessing"]["smoothing"]}
    inputs = build_inputs(data, spec, smoothing)
    tr, va = inputs["train"], inputs["val"]
    names = data.class_names
    exp = init_mlflow(f"exp{spec.experiment}", dry_run)
    params = {**spec.as_dict(), "n_train": len(tr["y"]), "n_val": len(va["y"]), "input_kind": inputs["kind"],
              "smoothing": smoothing, "dry_run": dry_run}
    row = {**spec.as_dict(), "n_train": len(tr["y"]), "n_val": len(va["y"])}
    tags = {"experiment": spec.experiment, "model": spec.model, "season": spec.season, "dry_run": str(dry_run)}
    run_dir = Path(out_dir) / spec.run_id
    with start_run(spec.run_id, params, tags, exp) as (run, writer):
        if spec.model == "random_forest":
            from sklearn.ensemble import RandomForestClassifier

            rcfg = cfg["models"]["random_forest"]
            rf = RandomForestClassifier(n_estimators=50 if dry_run else rcfg["n_estimators_grid"][-1],
                                        class_weight=rcfg["class_weight"], n_jobs=rcfg["n_jobs"],
                                        random_state=spec.seed)
            ts = time.time()
            rf.fit(tr["X"], tr["y"])
            train_s = time.time() - ts
            ts = time.time()
            pred = rf.predict(va["X"])
            infer_s = time.time() - ts
            row.update({"train_seconds": train_s, "n_params": int(sum(e.tree_.node_count for e in rf.estimators_))})
        else:
            import torch

            tcfg = {**cfg["experiments"]["training"]}
            if max_epochs:
                tcfg["max_epochs"] = max_epochs
            n_b = len(spec.bands)
            model = build_model(spec.model, n_b, spec.T_use, len(names), cfg["models"])
            row["n_params"] = n_params(model)
            tl = make_loader(tr["X"], tr["y"], tr["doy"], tcfg["batch_size"], True, spec.seed)
            vl = make_loader(va["X"], va["y"], va["doy"], 512, False, spec.seed)
            res = fit(model, tl, vl, names, tcfg, run_dir, spec.seed, writer, mlflow,
                      max_batches_per_epoch=max_batches, log=log)
            model.load_state_dict(torch.load(res["best_checkpoint"], weights_only=False)["model"])
            ts = time.time()
            probs, _, _ = predict(model, vl, next(model.parameters()).device)
            infer_s = time.time() - ts
            pred = probs.argmax(1)
            row.update({k: v for k, v in res.items() if k != "history"})
        m = classification_metrics(va["y"], pred, names)
        flat = flat_metrics(m, "val")
        mlflow.log_metrics({k: v for k, v in flat.items() if v == v})
        mlflow.log_metric("inference_seconds_val", infer_s)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "val_metrics.json").write_text(json.dumps(m, indent=1, default=float))
        row.update({"val_overall_accuracy": m["overall_accuracy"], "val_macro_f1": m["macro_f1"],
                    "val_weighted_f1": m["weighted_f1"], "val_balanced_accuracy": m["balanced_accuracy"],
                    "inference_seconds_val": infer_s, "wall_seconds": time.time() - t0,
                    "mlflow_run_id": run.info.run_id, "never_observed_values_train": tr["info"]["never_observed_values"]})
    return row
