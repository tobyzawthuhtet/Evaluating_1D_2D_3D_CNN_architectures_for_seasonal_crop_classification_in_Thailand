"""Unified command-line entry point.

    python -m src.cli <stage> [stage args...]
    python -m src.cli list

Stages map to the numbered scripts in ``scripts/``; arguments after the stage
name are passed through unchanged.
"""
from __future__ import annotations

import runpy
import sys

from .common.config import PROJECT_ROOT

STAGES = {
    "inspect": "01_inspect_inputs.py",
    "esri": "02_acquire_esri.py",
    "labels": "03_harmonize_labels.py",
    "acquire": "04_acquire_sentinel.py",
    "preprocess": "05_preprocess_satellite.py",
    "cubes": "06_build_seasonal_cubes.py",
    "splits": "07_create_spatial_splits.py",
    "samples": "08_extract_samples.py",
    "train": "09_train_models.py",
    "incremental": "10_run_incremental_experiments.py",
    "evaluate": "11_evaluate.py",
    "figures": "12_generate_figures.py",
}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help", "list"}:
        print(__doc__)
        for k, v in STAGES.items():
            ok = (PROJECT_ROOT / "scripts" / v).exists()
            print(f"  {k:<12} scripts/{v}{'' if ok else '   (not yet implemented)'}")
        return
    stage = sys.argv[1]
    if stage not in STAGES:
        sys.exit(f"unknown stage {stage!r}; run `python -m src.cli list`")
    script = PROJECT_ROOT / "scripts" / STAGES[stage]
    if not script.exists():
        sys.exit(f"stage {stage!r} ({script.name}) is not implemented yet")
    sys.argv = [str(script)] + sys.argv[2:]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
