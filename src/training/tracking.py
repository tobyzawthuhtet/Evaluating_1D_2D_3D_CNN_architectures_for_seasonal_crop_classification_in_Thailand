"""Experiment tracking: local MLflow file store + TensorBoard (pattern of agroforestry_mapping).

* MLflow: ``data/mlruns`` file store, no server; one experiment per stage
  (``scc_<stage>``, dry runs use ``scc_<stage>_dryrun``). Browse with
  ``mlflow ui --backend-store-uri file:///work/cmcc/zt07026/thai_crop_model_7_class/data/mlruns``.
* TensorBoard: ``outputs/tensorboard/<experiment>/<run_name>``: loss/train,
  loss/val, overall/val_OA, overall/val_macro_f1, lr, time/epoch_seconds and
  per-class ``f1_class/<class>``, ``recall_class/<class>`` every epoch.
"""
from __future__ import annotations

import os
from contextlib import contextmanager

from ..common.config import ensure_dir, resolve

MLRUNS = "data/mlruns"
TB_ROOT = "outputs/tensorboard"


def experiment_name(stage: str, dry_run: bool) -> str:
    return f"scc_{stage}" + ("_dryrun" if dry_run else "")


def init_mlflow(stage: str, dry_run: bool) -> str:
    import mlflow

    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    mlflow.set_tracking_uri(f"file://{ensure_dir(MLRUNS)}")
    name = experiment_name(stage, dry_run)
    mlflow.set_experiment(name)
    return name


@contextmanager
def start_run(run_name: str, params: dict, tags: dict, experiment: str):
    """MLflow run + TensorBoard writer with the same name."""
    import mlflow
    from torch.utils.tensorboard import SummaryWriter

    from .layout import tensorboard_dir

    tb_dir = ensure_dir(tensorboard_dir(experiment, run_name))
    writer = SummaryWriter(log_dir=str(tb_dir))
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({**tags, "tensorboard_dir": str(tb_dir)})
        mlflow.log_params({k: (str(v) if isinstance(v, (list, dict, tuple)) else v) for k, v in params.items()})
        try:
            yield run, writer
        finally:
            writer.close()


def log_epoch(writer, mlflow_mod, epoch: int, row: dict, class_metrics: dict | None) -> None:
    writer.add_scalar("loss/train", row["train_loss"], epoch)
    writer.add_scalar("loss/val", row["val_loss"], epoch)
    writer.add_scalar("overall/val_OA", row["val_overall_accuracy"], epoch)
    writer.add_scalar("overall/val_macro_f1", row["val_macro_f1"], epoch)
    writer.add_scalar("lr", row["lr"], epoch)
    writer.add_scalar("time/epoch_seconds", row["epoch_seconds"], epoch)
    if class_metrics:
        for cls, st in class_metrics.items():
            key = cls.replace(" ", "_")
            if st["f1"] == st["f1"]:                      # skip NaN (class absent)
                writer.add_scalar(f"f1_class/{key}", st["f1"], epoch)
                writer.add_scalar(f"recall_class/{key}", st["recall"], epoch)
    mlflow_mod.log_metrics({k: v for k, v in row.items() if isinstance(v, (int, float)) and v == v}, step=epoch)
