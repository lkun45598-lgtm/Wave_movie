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

Metrics were computed from 500 decoded full-field test samples.

| Scope | PSNR (dB) | Correlation | RMSE | Standard-deviation ratio |
|---|---:|---:|---:|---:|
| All channels | 35.3965 | 0.8953 | 6.6737 × 10⁻⁴ | 0.8142 |
| `Vy` | 35.9020 | 0.9157 | 5.3848 × 10⁻⁴ | 0.8200 |

The full machine-readable report is available in `results/metrics/physical_metrics_test500.json`.

### Runtime Record

- Model parameters: 50.851248 million
- Training: 410 epochs with two-GPU DistributedDataParallel
- Full training phase: 7,655.516 s (approximately 2 h 7 min 36 s)
- Optimization loop: approximately 2 h 5 min 31 s
- Best internal epoch index: 399, corresponding to epoch 400
- Test inference: 500 full fields in approximately 6 min 25 s
- Effective test throughput: approximately 1.30 fields/s, or 0.77 s per full field

The inference timing includes six-patch reconstruction/stitching and metric computation.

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
wavelet_resshift/       Lean training framework and model implementations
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
