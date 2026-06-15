# Bohai XYZ sparse-mask 2x reconstruction results

This directory stores selected evaluation artifacts for the Bohai Sea
three-component sparse wavefield reconstruction experiments.

## Current Main Result

- `resshift_xyz_joint_bs32_200ep/`: XYZ-joint ResShift reconstruction trained on
  the sparse-mask 2x dataset with batch size 32 for 200 epochs.

## Task Definition

- HR target: full-field `[Vx, Vy, Vz]` on a `200 x 150` grid.
- Sparse observation: 25% regular grid observations generated from the HR field,
  with unobserved locations zero-filled.
- Baseline: linear interpolation from sparse samples to the full field.
- Model input: 5 temporal frames of
  `[Vx_sparse, Vx_interp, Vy_sparse, Vy_interp, Vz_sparse, Vz_interp, mask_observed]`,
  i.e. 35 condition channels.
- Model output: center-frame full-field `[Vx, Vy, Vz]`.
- Evaluation focuses on all, observed, missing, and active-missing regions.

This is a same-grid sparse reconstruction / interpolation-refinement task, not
a geometric image upsampling task: both input and output are `200 x 150`.

## Code Entry Points

- Dataset loader and predict-only optimization:
  `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/datasets/OceanNPY.py`
- Training / prediction launcher:
  `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/main.py`
- Checkpoint loading fix for lazy Swin layers:
  `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/trainers/base.py`
  and
  `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/models/swin_Transformer/Swin_Transformer.py`
- XYZ ResShift full experiment:
  `Ocean-Agent-SDK_core/scripts/run_bohai_xyz_resshift_sparsemask2x_bs32.sh`
- Baseline config generator:
  `Ocean-Agent-SDK_core/scripts/generate_bohai_xyz_sparsemask2x_baseline_configs.py`
- Baseline validation:
  `Ocean-Agent-SDK_core/scripts/check_bohai_xyz_sparsemask2x_baselines.py`
- Baseline training / prediction helpers:
  `Ocean-Agent-SDK_core/scripts/run_bohai_xyz_sparsemask2x_baseline_full.sh`,
  `Ocean-Agent-SDK_core/scripts/launch_bohai_xyz_sparsemask2x_predict_queue.sh`
- Evaluation and every-10-frame visualization:
  `Ocean-Agent-SDK_core/scripts/evaluate_visualize_bohai_xyz_sparsemask.py`
- Paper-result package generation:
  `Ocean-Agent-SDK_core/scripts/generate_bohai_paper_results_v1.py`
  and `Ocean-Agent-SDK_core/scripts/make_bohai_paper_results_v1.py`

## Config Partitions

- Main XYZ ResShift configs:
  `Ocean-Agent-SDK_core/configs/bohai_xyz_2x/bohai_xyz_sparsemask_2x_resshift_mse_aux_200ep_gpu0.yaml`
  and
  `Ocean-Agent-SDK_core/configs/bohai_xyz_2x/bohai_xyz_sparsemask_2x_resshift_mse_aux_bs32_200ep_gpu0.yaml`
- Multi-model baseline configs:
  `Ocean-Agent-SDK_core/configs/bohai_xyz_2x/baselines_xyz_sparsemask2x/`

## Result Packages

- Main archived ResShift result:
  `docs/results/bohai-xyz-sparsemask-2x/resshift_xyz_joint_bs32_200ep/`
- Current paper-style result package:
  `docs/results/bohai-xyz-sparsemask-2x/resshift_xyz_joint_bs32_200ep/paper_results_v1_current/`
- PPT-clean paper figures and tables:
  `docs/results/bohai-xyz-sparsemask-2x/resshift_xyz_joint_bs32_200ep/paper_results_ppt_clean/`
- Multi-model comparison metrics and selected figures:
  `plot/bohai_multimodel_compare_expanded_outputs/`
- LaTeX-style radial spectrum figures:
  `plot/bohai_multimodel_compare_latex_spectrum_refstyle2/`
- CSV experiment tables in paper-comparison format:
  `plot/bohai_experiment_tables/`

## Current Multi-model Summary

The latest multi-model comparison evaluates Linear Interp., FNO, M2NO2d,
MWT2d, Galerkin Transformer, SwinIR, Swin Transformer, EDSR, UNet2D,
Temporal3DUNet, and ResShift under the same Bohai-XYZ sparse-mask protocol.

Full-field XYZ highlights:

| Method | RMSE | PSNR | SSIM | rel2 |
| --- | ---: | ---: | ---: | ---: |
| Linear Interp. | 0.026861 | 54.740 | 0.715852 | 1.047150 |
| SwinIR | 0.010445 | 62.945 | 0.861881 | 0.407176 |
| M2NO2d | 0.010825 | 62.634 | 0.855991 | 0.421990 |
| ResShift | 0.010053 | 63.277 | 0.859381 | 0.391913 |

Active-missing XYZ highlights:

| Method | RMSE | PSNR | HIMSE | CSI |
| --- | ---: | ---: | ---: | ---: |
| Linear Interp. | 0.038514 | 51.610 | 0.001483 | 0.857242 |
| SwinIR | 0.014935 | 59.839 | 0.000223 | 0.882832 |
| M2NO2d | 0.015450 | 59.544 | 0.000239 | 0.855318 |
| ResShift | 0.014345 | 60.189 | 0.000206 | 0.894280 |

Interpretation boundary: ResShift is the strongest current model on RMSE,
rel2, HIMSE, and active-missing CSI. SwinIR is slightly higher on full-frame
SSIM, so the result should not be described as ResShift being best on every
metric.

## Not Archived Here

Large checkpoints, raw predictions, local PPT files, PDF references, and
temporary plotting style sweeps are intentionally not part of this result
package. They remain local under `/data1/user/lz/wave_movie/testouts` or the
working directory unless explicitly selected for archival.
