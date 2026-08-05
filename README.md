# Wavelet-ResShift for New Zealand Wavefield Super-Resolution

This repository provides the implementation, experiment configurations, evaluation artifacts, and figures for fourfold spatial super-resolution of New Zealand seismic wavefields. The evaluated methods are Bicubic interpolation, EDM, FNO, U-Net, and the proposed Wavelet-ResShift model.

## Task Definition

- **Input:** native low-resolution wavefield, `50 × 37 × 3` (`Vx`, `Vy`, `Vz`)
- **Output:** reconstructed high-resolution wavefield, `200 × 148 × 3`
- **Scale:** 4× along each spatial axis
- **Frames used for training:** 5–59
- **Evaluation:** held-out event split

This is **same-time spatial reconstruction**, not temporal forecasting. A frame at time `t` is reconstructed at higher spatial resolution from the corresponding native LR field; the model does not predict a future frame hundreds of seconds ahead.

## Included Methods

| Method | Role | Implementation |
|---|---|---|
| Bicubic | Non-learned baseline | Generated directly from native LR arrays during evaluation and plotting |
| EDM | Diffusion baseline | `wavelet_resshift/models/edm/` |
| FNO | Fourier neural operator baseline | `wavelet_resshift/models/fno/` |
| U-Net | Convolutional baseline | `wavelet_resshift/models/unet/` |
| Wavelet-ResShift | Proposed method | `wavelet_resshift/models/resshift/` and `wavelet_resshift/trainers/` |

The best run uses the registry name `WaveletResshiftV4` and the actual V5 network target `models.resshift.models.wavefront_v5.UNetModelSwinWaveletV5`. The frozen run configuration in `results/metadata/training_config_exact.yaml` is the authoritative record of the completed experiment.

## Verified Best-Run Results

The general physical evaluator reports metrics from 500 decoded full-field test
samples. Its machine-readable report is available at
`results/metrics/physical_metrics_test500.json`.

| Scope | PSNR (dB) | Correlation | RMSE | Standard-deviation ratio |
|---|---:|---:|---:|---:|
| All channels | 35.3965 | 0.8953 | 6.6737 × 10⁻⁴ | 0.8142 |
| `Vy` | 35.9020 | 0.9157 | 5.3848 × 10⁻⁴ | 0.8200 |

The evaluator also supports optional wavefront structure metrics through
`--structure-metrics`.

## Full-Test WDM-Paper Evaluation

The repository also includes the completed full-test-set comparison used for
the paper-style model table. It evaluates all 1,265 held-out samples in
decoded physical space, averages each metric over `Vx`, `Vy`, and `Vz`, and
uses the same fixed global amplitude statistics for every method.

`WDM-paper metrics` describes the evaluation protocol adapted from Yi et al.
(2026); it is not an additional model. The compared methods are Bicubic, EDM,
FNO, U-Net, and Wavelet-ResShift v5.

| Method | MAE ↓ | RMSE ↓ | PSNR ↑ | SSIM ↑ | CSI ↑ | HIMSE ↓ | Spectral Error ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 0.002060 | 0.004734 | 29.303 | 0.6746 | 0.1944 | 6.22 × 10⁻⁴ | 1.0011 |
| EDM | 0.000349 | 0.000932 | 43.755 | 0.9593 | 0.4618 | 5.73 × 10⁻⁵ | 0.6010 |
| FNO | 0.000552 | 0.001493 | 39.546 | 0.9017 | 0.0823 | 1.42 × 10⁻⁴ | 1.3252 |
| U-Net | 0.000342 | 0.001017 | 43.009 | 0.9593 | 0.3781 | 7.88 × 10⁻⁵ | 0.8920 |
| **Wavelet-ResShift v5** | **0.000267** | **0.000668** | **46.458** | **0.9726** | **0.5633** | **2.40 × 10⁻⁵** | **0.4319** |

The complete WDM-paper metric set contains MAE, MSE, RMSE, fixed-range PSNR,
7 × 7-window SSIM, multi-threshold CSI, high-intensity MSE (HIMSE), absolute
amplitude quantile errors at P68.3/P93.6/P97.5, and radially averaged
log-power-spectrum error. CSI uses the global absolute-amplitude P90, P95, and
P99 thresholds; HIMSE uses P99. The threshold values are stored in
`results/metrics/wdm_paper/threshold_stats.npy`.

The release includes the original summary and per-sample artifacts:

- `results/metrics/wdm_paper/wdm_eval_results.json`
- `results/metrics/wdm_paper/bicubic_results.json`
- `results/metrics/wdm_paper/full_eval_console_output.txt`
- `results/metrics/wdm_paper/per_sample_*.npz` (1,265 samples per component)
- `results/metrics/wdm_paper/threshold_stats.npy`

The implementation is shared by
`wavelet_resshift/evaluation/wdm_metrics.py`,
`scripts/evaluate_wdm_paper_metrics.py`, and
`scripts/evaluate_bicubic_wdm_metrics.py`.

### Runtime Record

- Model parameters: 50.851248 million
- Training: 410 epochs with two-GPU DistributedDataParallel
- Full training phase: 7,655.516 s (approximately 2 h 7 min 36 s)
- Optimization loop: approximately 2 h 5 min 31 s
- Best internal epoch index: 399, corresponding to epoch 400
- Test inference: 500 full fields in approximately 6 min 25 s
- Effective test throughput: approximately 1.30 fields/s, or 0.77 s per full field

The inference timing includes full-coverage overlapping patch reconstruction/stitching
and metric computation.

## Final Figures

### Five-Model Comparison at Frame 30

![Five-model qualitative comparison](results/figures/S1.HNCZ_Vy_frame30_five_model_qualitative_horizontal.png)

This figure compares native LR with Bicubic, EDM, FNO, U-Net, and Wavelet-ResShift reconstructions for `S1.HNCZ`, `Vy`, frame 30 (`t = 120 s`). The lower row reports absolute errors computed against the HR reference.

### Wavelet-ResShift Across Five Frames

![Wavelet-ResShift frames 10–50](results/figures/S1.HNCZ_Vy_wavelet_resshift_frames10-20-30-40-50_horizontal.png)

The columns correspond to frames 10, 20, 30, 40, and 50, or 40, 80, 120, 160, and 200 seconds. Rows show native LR, HR reference, Wavelet-ResShift reconstruction, and absolute error.

## Repository Layout

```text
assets/                 New Zealand topography used by the plotting pipeline
configs/                Portable EDM, FNO, U-Net, and Wavelet-ResShift configs
docs/                   Dataset, results, and reproducibility notes
results/                Final metrics, logs, samples, metadata, and figures
scripts/                Training, inference, evaluation, and plotting entry points
wavelet_resshift/       Lean training framework, models, and evaluation modules
```

## Installation

Python 3.10 or newer is recommended. Install a CUDA-compatible PyTorch build for the target system, then install the remaining dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Training

Prepare the event-split dataset and source-location metadata as described in `docs/DATASET.md`, then run:

```bash
DATASET_ROOT=/path/to/nz_wavefield_xyz_4x_eventsplit_aligned_offset2_f5to59_seed42 \
SOURCE_INFO_PATH=/path/to/source_information.txt \
PHYS_GPUS=0,1 \
bash scripts/train_wavelet_resshift_v5.sh
```

The launcher creates a runtime copy of the portable configuration, injects the local data paths, starts two-process DDP training, and evaluates 500 held-out samples after training.

Baseline models can be trained with the common entry point:

```bash
cd wavelet_resshift
python main.py --config ../configs/nz_wavefield_unet2d_xyz_4x_f5to59.yaml
```

Update `data.dataset_root`, `log.log_dir`, and `train.saving_path` in the selected baseline configuration for the local environment. Use `main_ddp.py` through `torchrun` for distributed training.

## Evaluation and Plotting

`results/metrics/wdm_paper/` contains the completed full-test WDM-paper
results. To reproduce them, restore the corresponding external run directories
and checkpoints listed in `MODEL_WEIGHTS.md`, then run:

```bash
python scripts/evaluate_wdm_paper_metrics.py
python scripts/evaluate_bicubic_wdm_metrics.py
```

These commands write to `results/metrics/wdm_paper/`. They require the
dataset paths and model run directories that are intentionally excluded from
the release repository.

For the general single-model physical evaluator:

```bash
python scripts/evaluate_nz_wavelet_resshift.py \
  --run /path/to/run \
  --checkpoint best_model.pth \
  --num-samples 500

python scripts/plot_wavefield_horizontal_comparisons.py \
  --edm-run /path/to/edm-run \
  --fno-run /path/to/fno-run \
  --unet-run /path/to/unet-run \
  --wavelet-run /path/to/wavelet-resshift-run

python scripts/plot_wavefield_model_comparisons.py --help
```

The topography file defaults to `assets/topo_coordintaes_NZL_utm.dat`. Plot labels use projected coordinates in kilometres, signed red-white-blue wavefield amplitudes, and non-negative absolute error `|prediction − HR|`.

## Model Weights

Checkpoint files are intentionally excluded from Git history. Model-based backup locations for the EDM, FNO, U-Net, and Wavelet-ResShift checkpoints are documented in `MODEL_WEIGHTS.md`; backup integrity values remain in the backup-wide `SHA256SUMS` manifest.

See `docs/REPRODUCIBILITY.md` for the exact reproduction protocol and `README_ZH.md` for a Chinese summary.
