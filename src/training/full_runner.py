"""Full (non-dry) execution of one RunSpec on the processed-sample cache.

Train on TRAIN, early-stop / select on VALIDATION, save the best checkpoint, the
validation probabilities and metrics. The test split is never loaded here.

MLflow artifacts per run (agroforestry_mapping pattern):
  epochs/epoch_NNN/  every ``preview_every`` epochs + the stopping epoch (deep models):
      confusion_matrix_val.png / .csv, val_metrics_per_class.json, val_predictions.parquet,
      prediction_preview.png (fixed validation windows)
  predictions/epoch_NNN.png   the same preview figure (flat list, also in TensorBoard)
  best/   the same set for the restored best checkpoint (RF: its only model)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..evaluation.metrics import classification_metrics, flat_metrics
from ..features.store import GPUData, ProcessedStore, doy_vector, layout
from ..features.phenology import STAGES
from ..features.patches import BANDS
from ..models.networks import INPUT_KIND, apply_variant, build_model, n_params
from .experiments import RunSpec


def config_key(spec: RunSpec) -> str:
    """Identity of a training configuration (shared between experiments)."""
    return (f"{spec.model}|{spec.season}|T{spec.T_use}|{','.join(spec.bands)}|s{spec.seed}|{','.join(spec.doy_stages)}"
            + ("|cw" if spec.class_weighting else "") + (f"|v{spec.model_variant}" if spec.model_variant else "")
            + (f"|f{spec.train_fraction:g}" if spec.train_fraction < 1 else "")
            + (f"|d{spec.train_spacing}" if spec.train_spacing else ""))


def class_weights(y: np.ndarray, n_classes: int, cap: float = 20.0) -> np.ndarray:
    """Inverse-frequency weights from TRAINING labels, normalised to mean 1, capped."""
    cnt = np.bincount(y, minlength=n_classes).astype(float)
    w = np.where(cnt > 0, cnt.sum() / np.maximum(cnt, 1) / n_classes, 0.0)
    w = np.minimum(w / w[cnt > 0].mean(), cap)
    return w.astype(np.float32)


class DeviceCache:
    """Keeps the processed train/val arrays of ONE (season, T') on the GPU between runs."""

    def __init__(self):
        self.key, self.data = None, {}
        self.previews = {}

    def preview(self, store: ProcessedStore, T: int, stats: dict, cfg: dict):
        from ..evaluation.preview import PreviewSet

        k = (store.season, T)
        if k not in self.previews:
            self.previews = {k: PreviewSet(store.season, T, stats, cfg, store.meta)}   # keep one
        return self.previews[k]

    def get(self, store: ProcessedStore, T: int, split: str):
        key = (store.season, T)
        if key != self.key:
            self.key, self.data = key, {}
            import torch

            torch.cuda.empty_cache()
        if split not in self.data:
            self.data[split] = store.processed(T, split)
        return self.data[split]


def run_full(spec: RunSpec, store: ProcessedStore, cfg: dict, out_root: str | Path, cache: DeviceCache,
             rf_params: dict | None = None, log=print, max_epochs: int | None = None) -> dict:
    import mlflow
    import torch

    from .tracking import init_mlflow, start_run
    from .trainer import fit, predict

    t0 = time.time()
    models_cfg, tcfg = apply_variant(cfg["models"], {**cfg["experiments"]["training"]}, spec.model_variant)
    if max_epochs:
        tcfg["max_epochs"] = max_epochs
    stats = store.ensure(spec.T_use)
    Xtr, Dtr = cache.get(store, spec.T_use, "train")
    Xva, Dva = cache.get(store, spec.T_use, "val")
    ytr, yva = store.labels("train"), store.labels("val")
    if spec.train_fraction < 1:                              # stratified, spatially spread training subset
        from .subsample import train_subset

        sel = train_subset(store.index("train"), spec.train_fraction, seed=42)
        Xtr, Dtr, ytr = np.asarray(Xtr[sel]), np.asarray(Dtr)[sel], ytr[sel]
        log(f"training subset: {len(sel):,} of {len(store.index('train')):,} samples (fraction {spec.train_fraction:g})")
    if spec.train_spacing:                                   # thinned training anchors (no / less patch overlap)
        from .subsample import spaced_subset

        sel = spaced_subset(store.index("train"), spec.train_spacing, seed=42)
        Xtr, Dtr, ytr = np.asarray(Xtr[sel]), np.asarray(Dtr)[sel], ytr[sel]
        log(f"training anchors >= {spec.train_spacing} px apart: {len(sel):,} of {len(store.index('train')):,} samples, "
            f"per class {np.bincount(ytr, minlength=len(store.class_names)).tolist()}")
    bands = [BANDS.index(b) for b in spec.bands]
    kind = INPUT_KIND[spec.model]
    names = store.class_names
    keep = [s in spec.doy_stages for s in STAGES]
    from .layout import paths as _paths

    exp = init_mlflow(_paths(spec.experiment, spec.train_fraction)["mlflow_stage"], dry_run=False)
    run_dir = Path(out_root) / spec.run_id
    row = {**spec.as_dict(), "config_key": config_key(spec), "n_train": len(ytr), "n_val": len(yva)}
    tags = {"experiment": spec.experiment, "model": spec.model, "season": spec.season, "config_key": config_key(spec),
            "class_weighting": str(spec.class_weighting), "model_variant": spec.model_variant or "base"}
    params = {**spec.as_dict(), "n_train": len(ytr), "n_val": len(yva), "input_kind": kind,
              "augment": bool(tcfg.get("augment")) and kind in ("patch2d", "patch3d"),
              "smoothing": cfg["preprocessing"]["smoothing"], "training": tcfg}
    colors = {c["name"]: c["color"] for c in cfg["labels"]["classes"]}
    try:
        pset = cache.preview(store, spec.T_use, stats, cfg)
    except Exception as e:                                   # previews are diagnostics only
        log(f"preview windows unavailable: {e!r}")
        pset = None
    val_ids = store.index("val")["sample_id"].to_numpy()

    def log_artifacts(prefix: str, probs, y, m, predict_fn, epoch_label, step=None):
        import pandas as pd

        from ..evaluation.preview import confusion_figure, preview_figure

        cm = np.asarray(m["confusion_matrix"])
        lbl = f"epoch {epoch_label}" if isinstance(epoch_label, int) else epoch_label
        fig = confusion_figure(cm, names, f"{spec.run_id} - validation - {lbl}\n"
                                          f"OA {m['overall_accuracy']:.3f}  macro-F1 {m['macro_f1']:.3f}")
        mlflow.log_figure(fig, f"{prefix}/confusion_matrix_val.png")
        if writer is not None and step is not None:
            writer.add_figure("confusion/val", fig, step, close=False)
        import matplotlib.pyplot as plt
        plt.close(fig)
        mlflow.log_text(pd.DataFrame(cm, index=names, columns=names).to_csv(), f"{prefix}/confusion_matrix_val.csv")
        mlflow.log_dict({k: v for k, v in m.items() if k != "confusion_matrix"}, f"{prefix}/val_metrics_per_class.json")
        tmpdir = run_dir / "_artifact_tmp"
        tmpdir.mkdir(parents=True, exist_ok=True)
        tmp = tmpdir / "val_predictions.parquet"
        pd.DataFrame({"sample_id": val_ids, "y_true": np.asarray(names)[y], "y_pred": np.asarray(names)[probs.argmax(1)],
                      "p_max": probs.max(1).astype(np.float32)}).to_parquet(tmp)
        mlflow.log_artifact(str(tmp), prefix)
        tmp.unlink(missing_ok=True)
        if pset is not None:
            pf = preview_figure(predict_fn, pset, store.class_codes, names, colors, epoch_label, spec.run_id)
            mlflow.log_figure(pf, f"{prefix}/prediction_preview.png")
            if step is not None:
                mlflow.log_figure(pf, f"predictions/epoch_{step:03d}.png")
                if writer is not None:
                    writer.add_figure("predictions/preview", pf, step, close=False)
                    writer.flush()
            plt.close(pf)

    with start_run(spec.run_id, params, tags, exp) as (run, writer):
        if spec.model == "random_forest":
            from sklearn.ensemble import RandomForestClassifier
            import joblib

            def flat(X):
                return np.ascontiguousarray(np.asarray(X[:, :, :, 4, 4][:, :, bands], np.float32)
                                            .transpose(0, 2, 1).reshape(len(X), -1))
            rf = RandomForestClassifier(**(rf_params or {}), class_weight=cfg["models"]["random_forest"]["class_weight"],
                                        n_jobs=cfg["models"]["random_forest"]["n_jobs"], random_state=spec.seed)
            ts = time.time()
            rf.fit(flat(Xtr), ytr)
            train_s = time.time() - ts
            ts = time.time()
            probs = rf.predict_proba(flat(Xva))
            infer_s = time.time() - ts
            run_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(rf, run_dir / "model.joblib", compress=3)
            row.update({"train_seconds": train_s, "n_params": int(sum(e.tree_.node_count for e in rf.estimators_)),
                        "rf_params": json.dumps(rf_params), "epochs_run": np.nan})
            mlflow.log_params({f"rf_{k}": v for k, v in (rf_params or {}).items()})

            def rf_predict(x, d):
                xf = np.asarray(x[:, :, :, 4, 4][:, :, bands], np.float32).transpose(0, 2, 1).reshape(len(x), -1)
                return rf.predict_proba(xf)
            log_artifacts("best", probs, yva, classification_metrics(yva, probs.argmax(1), names), rf_predict, "final model")
        else:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            mk = lambda X, y, D, bs, sh, aug: GPUData(X, y, D if spec.model == "cnn3d_doy" else None, kind, bands, keep,
                                                      dev, bs, sh, spec.seed, augment=aug)
            tl = mk(Xtr, ytr, Dtr, tcfg["batch_size"], True, bool(tcfg.get("augment", False)))
            vl = mk(Xva, yva, Dva, 2048, False, False)                      # never augment validation
            cw = class_weights(ytr, len(names), tcfg.get("class_weight_cap", 20.0)) if spec.class_weighting else None
            if cw is not None:
                mlflow.log_dict(dict(zip(names, cw.tolist())), "class_weights.json")
                row["class_weights"] = json.dumps(dict(zip(names, np.round(cw, 3).tolist())))
            model = build_model(spec.model, len(bands), spec.T_use, len(names), models_cfg)
            row["n_params"] = n_params(model)
            bands_t = torch.as_tensor(bands, device=dev)

            def nn_predict(x, d, mdl=model):
                tx = torch.from_numpy(np.ascontiguousarray(x)).to(dev)
                if kind in ("pixel", "flat"):
                    tx = tx[:, :, :, 4, 4]
                xb = layout(tx, kind, bands_t)
                mdl.eval()
                with torch.no_grad():
                    if spec.model == "cnn3d_doy":
                        logits = mdl(xb, torch.from_numpy(doy_vector(d, keep)).to(dev))
                    else:
                        logits = mdl(xb)
                return torch.softmax(logits.float(), 1).cpu().numpy()

            def on_epoch(epoch, mdl, p_val, y_val, m_val):
                log_artifacts(f"epochs/epoch_{epoch:03d}", p_val, y_val, m_val,
                              lambda x, d: nn_predict(x, d, mdl), epoch, step=epoch)

            res = fit(model, tl, vl, names, tcfg, run_dir, spec.seed, writer, mlflow, log=log, class_weights=cw,
                      epoch_callback=on_epoch, callback_every=tcfg.get("preview_every", 10))
            ck = torch.load(res["best_checkpoint"], weights_only=False)
            model.load_state_dict(ck["model"])
            ts = time.time()
            probs, _, _ = predict(model, vl, dev)
            infer_s = time.time() - ts
            best_ep = int(ck["epoch"]) + 1
            log_artifacts("best", probs, yva, classification_metrics(yva, probs.argmax(1), names),
                          nn_predict, f"best checkpoint (epoch {best_ep})")
            row["best_epoch"] = best_ep
            row.update({k: v for k, v in res.items() if k != "history"})
            del tl, vl
        m = classification_metrics(yva, probs.argmax(1), names)
        mlflow.log_metrics({k: v for k, v in flat_metrics(m, "val").items() if v == v})
        mlflow.log_metric("inference_seconds_val", infer_s)
        np.savez_compressed(run_dir / "val_probs.npz", probs=probs.astype(np.float16), y=yva)
        (run_dir / "val_metrics.json").write_text(json.dumps(m, indent=1, default=float))
        row.update({"val_overall_accuracy": m["overall_accuracy"], "val_macro_f1": m["macro_f1"],
                    "val_weighted_f1": m["weighted_f1"], "val_balanced_accuracy": m["balanced_accuracy"],
                    **{f"val_f1_{k.replace(' ', '_')}": v["f1"] for k, v in m["per_class"].items()},
                    "inference_seconds_val": infer_s, "wall_seconds": time.time() - t0,
                    "mlflow_run_id": run.info.run_id, "run_dir": str(run_dir)})
    return row


def tune_rf(store: ProcessedStore, cfg: dict, T: int, subsample: int, seed: int = 42, log=print) -> dict:
    """Choose RF hyper-parameters on VALIDATION macro-F1 (train subsample, seed 42)."""
    from itertools import product

    from sklearn.ensemble import RandomForestClassifier

    rcfg = cfg["models"]["random_forest"]
    store.ensure(T)
    Xtr, _ = store.processed(T, "train")
    Xva, _ = store.processed(T, "val")
    ytr, yva = store.labels("train"), store.labels("val")
    rng = np.random.default_rng(seed)
    sub = np.sort(rng.choice(len(ytr), size=min(subsample, len(ytr)), replace=False))
    f = lambda X: np.ascontiguousarray(np.asarray(X[:, :, :, 4, 4], np.float32).transpose(0, 2, 1).reshape(len(X), -1))
    xt, xv = f(Xtr[sub]), f(Xva)
    rows = []
    for n, d, mf in product(rcfg["n_estimators_grid"], rcfg["max_depth_grid"], rcfg["max_features_grid"]):
        t = time.time()
        rf = RandomForestClassifier(n_estimators=n, max_depth=d, max_features=mf, class_weight=rcfg["class_weight"],
                                    n_jobs=rcfg["n_jobs"], random_state=seed).fit(xt, ytr[sub])
        mf1 = classification_metrics(yva, rf.predict(xv), store.class_names)["macro_f1"]
        rows.append({"n_estimators": n, "max_depth": d, "max_features": mf, "val_macro_f1": mf1, "seconds": time.time() - t})
        log(f"[rf-tune] {store.season} n={n} depth={d} mf={mf}: val macro-F1 {mf1:.4f} ({time.time() - t:.0f}s)")
    best = max(rows, key=lambda r: r["val_macro_f1"])
    return {"best": {k: best[k] for k in ("n_estimators", "max_depth", "max_features")}, "grid": rows,
            "subsample": int(len(sub)), "T": T, "selection": "validation macro-F1"}
