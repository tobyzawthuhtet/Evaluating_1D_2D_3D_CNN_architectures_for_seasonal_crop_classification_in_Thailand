# Evaluating 1D, 2D and 3D CNN architectures for seasonal crop classification in Thailand

Seasonal crop-type mapping in the Tha Chin River Basin (central Thailand) from weekly Sentinel-1 / Sentinel-2
data cubes. Six classifiers are compared under strictly spatially independent evaluation:

| Model | Input |
|---|---|
| Random Forest | pixel time series (6 features x T weeks) |
| 1D CNN | pixel time series |
| 1D CNN-LSTM | pixel time series |
| 2D CNN | 8 x 8 patch, all weeks and features stacked as channels |
| 3D CNN | 8 x 8 x T patch cube (joint space-time convolution) |
| 3D CNN + DoY | 3D CNN + phenological day-of-year inputs (green-up, peak, senescence) |

Seven classes: **Cassava, Corn, Paddy, Sugarcane** (field-survey parcels) and **Water, Trees, Built Area**
(Esri / Impact Observatory 10 m land cover). Three seasons per crop year (2022, 2023):

| Season | Period | Weekly steps T |
|---|---|---|
| Cool | 14 Oct - 14 Feb | 18 |
| Hot | 14 Feb - 14 May | 13 |
| Wet | 14 May - 14 Oct | 22 |

## Main results (test blocks, Experiment A, full season, 6 features)

Test overall accuracy / macro-F1:

| Model | Cool | Hot | Wet |
|---|---|---|---|
| 1D CNN | 0.815 / 0.795 | 0.813 / 0.774 | 0.763 / 0.763 |
| 1D CNN-LSTM | 0.819 / 0.800 | 0.817 / 0.785 | 0.764 / 0.765 |
| **2D CNN** | **0.866 / 0.846** | **0.879 / 0.850** | **0.821 / 0.821** |
| 3D CNN | 0.852 / 0.830 | 0.873 / 0.834 | 0.820 / 0.820 |
| 3D CNN + DoY | 0.852 / 0.830 | 0.865 / 0.823 | 0.821 / 0.821 |
| Random Forest | 0.799 / 0.761 | 0.799 / 0.751 | 0.706 / 0.702 |

Further analyses in this repository: an incremental analysis (6 cumulative feature sets x number of weeks,
1080 models) for early-season mapping, a day-of-year ablation (Experiment E), whole-basin 2023 maps with
map-level accuracy, and frozen-encoder transfer learning (3D CNN + DoY features + Random Forest with few labels).

## Method in brief

1. **Labels** - survey parcels assigned to a season (planting-harvest cycle overlaps >= 50 % of the season),
   13 crop types re-aggregated to 4 crop classes; Esri land cover (eroded, buffered) for the non-crop classes.
2. **Data cubes** - Sentinel-2 L2A (SCL cloud mask + 2 px dilation; NDVI, EVI, SAVI, NDWI) and Sentinel-1
   GRD (VV, VH in dB), 10 m, EPSG:32647, 7-day composites per season, stored as Zarr.
3. **Spatial split** - 5 km blocks, 70 / 15 / 15 % train / validation / test, 320 m buffers, linked fields
   kept together; leakage audit.
4. **Samples** - 8 x 8 px patches; training anchors >= 8 px apart (no overlapping training patches);
   complete validation / test sets; per-class caps.
5. **Training** - class-weighted cross-entropy (inverse class frequency, mean 1, cap 20), AdamW
   (lr 1e-3, weight decay 1e-4), reduce-on-plateau (factor 0.5, patience 2), batch 64, mixed precision,
   dihedral augmentation of patches, <= 100 epochs with early stopping (patience 5) on validation macro-F1,
   seed 42. Random Forest tuned on validation macro-F1. **The test blocks are never used for any choice.**
6. **Evaluation** - OA, per-class precision / recall / F1, macro-F1, confusion matrices on the test blocks;
   map accuracy on held-out pixels with natural class proportions.

## Repository layout

```
configs/        YAML configuration (project grid, data sources, labels, preprocessing, models, experiments)
src/            library code
  acquisition/    scene catalogues (NAS / STAC), Esri land cover
  labels/         parcel inspection, class harmonisation, rasterisation, validation
  preprocessing/  weekly Sentinel-1 / Sentinel-2 composites
  features/       gap filling + smoothing, patch store, phenology (DoY v3)
  sampling/       spatial split, patch index
  models/         1D CNN, 1D CNN-LSTM, 2D CNN, 3D CNN, 3D CNN + DoY
  training/       experiment registry, training loop, Random Forest, MLflow / TensorBoard tracking
  evaluation/     metrics, inference, site / basin prediction
  visualization/  diagnostic figures
  cli.py          `python -m src.cli <stage>`
scripts/        numbered pipeline stages (01 ... 20) and figure scripts
dashboard/      Flask dashboard (pipeline progress, training, maps, results)
notebooks/      EDA and dry-run notebooks (see notebooks/README.md)
jobs/lsf/       LSF batch job scripts used on the CMCC JUNO cluster
tests/          pytest unit tests
envs/           cluster environment (conda spec, frozen versions, activation script)
```

## Pipeline

| Stage | Script |
|---|---|
| Inspect reference vectors | `scripts/01_inspect_inputs.py` |
| Esri land cover | `scripts/02_acquire_esri.py` |
| Harmonised season labels | `scripts/03_harmonize_labels.py` (+ `03a`-`03d` remap / figures) |
| Scene catalogues | `scripts/04_acquire_sentinel.py` |
| Weekly composites | `scripts/05_preprocess_satellite.py` |
| Seasonal data cubes | `scripts/06_build_seasonal_cubes.py` |
| Spatial split | `scripts/07_create_spatial_splits.py` (+ `07b`, `07c` figures) |
| Samples, DoY inputs | `scripts/08_extract_samples.py`, `scripts/08b_extract_pheno_inputs.py` |
| Training (Experiments A, E, incremental analysis) | `scripts/09_train_models.py`, `scripts/train_lsf.sh` |
| Test evaluation | `scripts/11_evaluate.py` |
| Site and basin maps, map accuracy | `scripts/12_predict_regions.py`, `12c_predict_basin.py`, `12d_basin_accuracy.py` |
| Response surfaces, earliness | `scripts/14_response_surface.py`, `scripts/16_earliness_analysis.py`, `17_early_vs_full_maps.py` |
| Transfer learning | `scripts/18_transfer_rf.py` (+ `18b`-`18d` figures) |
| Figures | `scripts/13*`, `15*`, `18d_expE_figure.py`, `eda_timeseries.py` |

## Installation

```bash
conda env create -f environment.yml        # generic
conda activate seasonal_crop
# CMCC JUNO cluster: envs/seasonal_crop_juno.yml (built with envs/build_env.lsf), then
# source envs/activate_juno.sh;  exact versions in envs/seasonal_crop_juno.freeze.txt
pytest tests
```

Main versions: Python 3.10, PyTorch 2.5.1 (CUDA 12.1), scikit-learn 1.7.2, GDAL 3.10, Rasterio 1.4,
GeoPandas 1.1, NumPy 2.2, pandas 2.3, Zarr 2.18, MLflow.

## Configuration

All settings live in `configs/*.yaml`. `configs/data_sources.yaml` contains placeholders for the
institutional data archive that has to be set before stages 04-06 can run:

| Placeholder | Meaning |
|---|---|
| `<NAS_HOST>:<PORT>` | scene catalogue API of the local Sentinel archive |
| `<ARCHIVE_ROOT_A>`, `<ARCHIVE_ROOT_B>`, `<ARCHIVE_ROOT_C>` | mount points of the Sentinel-1 / Sentinel-2 archives |

Sentinel-2 can alternatively be read from the Microsoft Planetary Computer (`source: planetary_computer`).

## Running

```bash
python -m src.cli list                                   # all stages
python scripts/09_train_models.py --experiments A        # Experiment A, all seasons
scripts/train_lsf.sh "cool hot wet" A --procs 2          # same as LSF GPU job(s)
python scripts/11_evaluate.py --experiments A            # test evaluation (once)
python dashboard/app.py                                  # dashboard on port 8767
```

The job scripts in `jobs/lsf/` contain the queue, core, memory and wall-time settings used on JUNO
(paths and the project code are specific to that cluster).

## Data availability

Data, trained models and outputs are not part of this repository. Sentinel-1 / Sentinel-2 data are freely
available from the Copernicus Data Space Ecosystem; the Esri / Impact Observatory land-cover maps are
available under CC BY 4.0. The field-survey parcels of the Thai Office of Agricultural Economics are not
public.

## Citation

Manuscript in preparation.
