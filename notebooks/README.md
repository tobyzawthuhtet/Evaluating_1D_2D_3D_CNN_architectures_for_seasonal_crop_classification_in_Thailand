# Notebook chain (EDA + dry runs)

Run in order; each notebook reads what the previous ones wrote (`data/processed/dryrun/`).
All modelling notebooks are **dry runs** (small samples, few batches, MLflow experiments
suffixed `_dryrun`). The test partition is only counted, never extracted or evaluated.

| # | notebook | what to check before moving on |
|---|---|---|
| 00 | setup_and_inventory | integrity gate all `True`; pending decisions list |
| 01 | eda_labels_and_splits | class areas, 70/15/15 balance, leakage audit, spatial dependence |
| 02 | eda_timeseries | gap filling before/after, seasonal profiles, JM separability, year-to-year stability, band redundancy |
| 03 | eda_patches | eligible anchors vs caps, purity sensitivity, missing data in patches, homogeneity, example patches |
| 04 | samples_dryrun | selection, extraction, missing-data filter, train-only standardisation, input shapes, truncation check, DoY features |
| 05 | models_dryrun | per-stage shapes, parameters, forward/backward, logits, T'=1 |
| 06 | training_dryrun | loop + MLflow + TensorBoard (per-class F1/recall) + checkpoint resume |
| 07 | experiments_dryrun | run grids A-E, duplicates, GPU-hour estimate, one tiny run per experiment |
| 08 | evaluation_inference_dryrun | full metric set on matched validation anchors, sample-region proposal, original + crop-constrained maps, GeoTIFF export |

Execute (saves outputs into the notebooks, stops at the first error):

```bash
python scripts/run_notebooks.py --all
python scripts/run_notebooks.py notebooks/06_training_dryrun.ipynb   # one notebook
```

Or open them in Jupyter with the `Python 3 (ipykernel)` kernel of the `geoai_clean` env.

Live tracking during notebooks 06-08:

```bash
tensorboard --logdir outputs/tensorboard --port 6006
mlflow ui --backend-store-uri file://<ARCHIVE_ROOT_B>/toby/thai_crop_model/data/mlruns --port 5000
```

The notebooks call the same `src/` code the full-run scripts will use
(`src/sampling/patch_index.py`, `src/features/patches.py`, `src/features/phenology.py`,
`src/models/networks.py`, `src/training/{trainer,runner,experiments,tracking}.py`,
`src/evaluation/{metrics,inference}.py`). Dry-run numbers are not results.
