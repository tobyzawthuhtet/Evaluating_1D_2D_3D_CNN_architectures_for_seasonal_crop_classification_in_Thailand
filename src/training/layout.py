"""Where a training experiment keeps its artefacts.

Experiments A-E share models/, outputs/results/, outputs/tensorboard/scc_exp<X>/ and the MLflow
experiments scc_exp<X>. The incremental analysis (experiment "INC": cumulative band sets x weeks) is
kept completely apart under outputs/incremental_analysis/, one sub-folder per training-set size:

  full_data_reference/   all training samples (stopped 2026-10-14 after 87 runs; kept as reference)
  subset_<pct>pct/       stratified training subset (configs: incremental_train_fraction), e.g. subset_25pct/

each with models/, results/, tensorboard/, logs/, figures/ and its own MLflow experiment
(scc_incremental_analysis = full data, scc_incremental_analysis_subset<pct> = subset).
"""
from __future__ import annotations

import re

INC_ROOT = "outputs/incremental_analysis"


def is_incremental(experiment: str) -> bool:
    return experiment == "INC"


def inc_fraction() -> float:
    from ..common.config import load_config

    return float(load_config()["experiments"]["training"].get("incremental_train_fraction", 1.0))


def _inc_tag(fraction: float) -> tuple[str, str]:
    if fraction >= 1.0:
        return "full_data_reference", "incremental_analysis"
    pct = round(100 * fraction)
    return f"subset_{pct}pct", f"incremental_analysis_subset{pct}"


def paths(experiment: str, fraction: float | None = None) -> dict:
    """Artefact folders; for INC ``fraction`` None = the configured training fraction."""
    if is_incremental(experiment):
        sub, stage = _inc_tag(inc_fraction() if fraction is None else fraction)
        root = f"{INC_ROOT}/{sub}"
        return {"root": root, "models": f"{root}/models", "results": f"{root}/results",
                "tensorboard": f"{root}/tensorboard", "figures": f"{root}/figures",
                "logs": f"{root}/logs", "mlflow_stage": stage}
    return {"root": ".", "models": "models", "results": "outputs/results",
            "tensorboard": f"outputs/tensorboard/scc_exp{experiment}", "figures": "outputs/figures",
            "logs": "outputs/logs", "mlflow_stage": f"exp{experiment}"}


def tensorboard_dir(mlflow_experiment: str, run_name: str) -> str:
    """TensorBoard folder for a run of MLflow experiment ``scc_<stage>``."""
    if mlflow_experiment.startswith("scc_incremental_analysis"):
        m = re.search(r"_f(\d+)_s\d+$", run_name)
        sub = f"subset_{int(m.group(1))}pct" if m else "full_data_reference"
        return f"{INC_ROOT}/{sub}/tensorboard/{run_name}"
    return f"outputs/tensorboard/{mlflow_experiment}/{run_name}"
