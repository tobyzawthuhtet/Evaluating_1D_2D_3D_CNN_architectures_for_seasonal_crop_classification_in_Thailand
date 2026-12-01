#!/usr/bin/env python
"""Copy the README figures (methodology, data preparation, modelling, evaluation, predictions) into docs/figures/ of the repository,
downscaled to at most 2400 px wide JPEG (quality 90) so the repository stays small.

    python scripts/export_repo_figures.py --project /path/to/thai_crop_model_7_class
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None
FIGS = [  # (source under <project>, target name) - grouped as in the methodology overview
    # 0 methodology
    ("master_paper_publication.jpg", "00_methodology_overview"),
    ("outputs/figures/method/fig_method_flowchart.png", "01_method_flowchart"),
    # 1 data and preparation
    ("outputs/figures/maps/location/location_map.png", "10_location_map"),
    ("outputs/figures/labels/crop_labels_2022.png", "11_crop_labels_2022"),
    ("outputs/reports/labels/harmonization_wet_2023_zoom.png", "12_label_harmonisation_wet_2023"),
    ("outputs/figures/eda_timeseries/seasonal_profiles_2023_gapfilled_smoothed.png", "13_seasonal_profiles_2023"),
    ("outputs/figures/cubes/cube3d_wet_2023_Suphanburi.png", "14_data_cube_wet_2023"),
    ("outputs/reports/splits/split_map.png", "15_spatial_split"),
    # 2 sampling and modelling
    ("outputs/figures/performance/fig_training_curves_expA.png", "20_training_curves_expA"),
    ("outputs/figures/performance/fig_expE_doy.png", "21_expE_doy_inputs"),
    # 3 evaluation
    ("outputs/figures/performance/fig1_overall_accuracy_by_season_grouped_bar.png", "30_test_oa_by_season"),
    ("outputs/figures/performance/fig4_classwise_f1_heatmap_by_season.png", "31_classwise_f1"),
    ("outputs/figures/performance/fig_confusion_grid_expA.png", "32_confusion_matrices_expA"),
    ("outputs/figures/performance/fig_2d_vs_3d.png", "33_2d_vs_3d"),
    ("outputs/figures/inc_subset_25pct/figures/surface3d_cool.png", "34_incremental_surface_cool"),
    ("outputs/figures/inc_subset_25pct/figures/surface3d_hot.png", "34_incremental_surface_hot"),
    ("outputs/figures/inc_subset_25pct/figures/surface3d_wet.png", "34_incremental_surface_wet"),
    ("outputs/figures/inc_subset_25pct/figures/heatmap_cool.png", "35_incremental_heatmap_cool"),
    ("outputs/figures/inc_subset_25pct/figures/heatmap_hot.png", "35_incremental_heatmap_hot"),
    ("outputs/figures/inc_subset_25pct/figures/heatmap_wet.png", "35_incremental_heatmap_wet"),
    ("outputs/figures/inc_subset_25pct/figures/earliness/earliness_curves_overall_accuracy.png", "36_earliness_curves"),
    ("outputs/transfer_rf/figures/learning_curve_overall_accuracy.png", "37_transfer_learning_curve"),
    ("outputs/transfer_rf/figures/confusion_grid.png", "38_transfer_confusion_matrices"),
    # 4 predictions
    ("outputs/figures/maps/basin/basin_cool_2023.png", "40_basin_cool_2023"),
    ("outputs/figures/maps/basin/basin_hot_2023.png", "40_basin_hot_2023"),
    ("outputs/figures/maps/basin/basin_wet_2023.png", "40_basin_wet_2023"),
    ("outputs/figures/maps/basin/basin_2d_vs_3ddoy_cool_2023.png", "41_basin_2d_vs_3ddoy_cool_2023"),
    ("outputs/figures/maps/basin/basin_2d_vs_3ddoy_hot_2023.png", "41_basin_2d_vs_3ddoy_hot_2023"),
    ("outputs/figures/maps/basin/basin_2d_vs_3ddoy_wet_2023.png", "41_basin_2d_vs_3ddoy_wet_2023"),
    ("outputs/figures/maps/site_site_Suphanburi.png", "42_site_Suphanburi_all_models"),
    ("outputs/figures/maps/early_vs_full/cool_2023_site_Suphanburi.png", "43_early_vs_full_cool_2023_Suphanburi"),
    ("outputs/figures/maps/early_vs_full/hot_2023_site_Suphanburi.png", "43_early_vs_full_hot_2023_Suphanburi"),
    ("outputs/figures/maps/early_vs_full/wet_2023_site_Suphanburi.png", "43_early_vs_full_wet_2023_Suphanburi"),
    ("outputs/figures/maps/early_vs_full/summary.png", "44_early_vs_full_summary"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--max-width", type=int, default=2400)
    args = ap.parse_args()
    out = Path(__file__).resolve().parents[1] / "docs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.jpg"):
        old.unlink()
    for src, name in FIGS:
        im = Image.open(Path(args.project) / src)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, "white")
            bg.paste(im, mask=im.split()[-1])
            im = bg
        else:
            im = im.convert("RGB")
        if im.width > args.max_width:
            im = im.resize((args.max_width, round(im.height * args.max_width / im.width)), Image.LANCZOS)
        p = out / f"{name}.jpg"
        im.save(p, quality=90, optimize=True)
        print(f"{p.name}: {im.width} x {im.height}, {p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
