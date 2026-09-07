# Wavelet-ResShift for Seismic Wavefield Super-Resolution

This repository contains the training, inference, evaluation, and baseline code
for reconstructing native fine-grid New Zealand seismic wavefields from
independently simulated coarse-grid fields.

## Task

- Input: one native `50 x 37 x 3` snapshot (`Vx`, `Vy`, `Vz`)
- Output: the same physical time on a `200 x 148 x 3` grid
- Spatial scale: 4x along each horizontal axis
- Training frames: indices 5-59
- Evaluation: 1,265 snapshots from 23 earthquake events excluded from training

The low-resolution input is produced by a separate coarse numerical simulation;
it is not an artificial downsampling of the fine-grid target. The released main
model is single-frame spatial reconstruction. Its `t_norm` input is a physical
time coordinate, not multiframe temporal fusion or future forecasting.

## Final Model

The authoritative configuration is
[`configs/nz_wavefield_wavelet_resshift_xyz_4x_v5_f5to59.yaml`](configs/nz_wavefield_wavelet_resshift_xyz_4x_v5_f5to59.yaml).
It uses:

- 15-step residual-shifting diffusion;
- a one-level Haar representation of all three velocity components;
- DWT/IWT for the U-Net's internal feature-scale changes;
- normalized `x`, `y`, and physical-time conditioning maps;
- subband-weighted MSE with weights `[1.0, 1.5, 1.5, 1.35]`;
- wavelet relative-L2 with weight `0.1`;
- physical-domain L1 with weight `1.0`.

The final model does not use source-relative maps, wavefront attention, joint
mixers, or structure losses. The public registry name is `WaveletResshift`, and
the denoiser target is
`models.resshift.models.unet.UNetModelSwinWavelet`.

## Compared Methods

The final reported comparison contains Bicubic, EDM, FNO, U-Net, EDSR, MWCNN,
SwinIR, HAT, DRCT, and Wavelet-ResShift. Task-adapted learned SR baselines are
implemented in [`wavelet_resshift/models/sr_baselines.py`](wavelet_resshift/models/sr_baselines.py).

Compact standard and geophysical metric tables are recorded in
[`docs/FINAL_MODEL_METRICS_SUMMARY.md`](docs/FINAL_MODEL_METRICS_SUMMARY.md).
Large predictions and checkpoints are intentionally not stored in Git.

## Repository Layout

```text
assets/                 Map assets used by the plotting code
configs/                Portable main-model, baseline, and ablation configs
docs/                   Dataset, metric, and reproducibility documentation
results/                Generated local evaluation artifacts (Git-ignored)
scripts/                Training, inference, evaluation, and plotting tools
tests/                  Regression and release tests
wavelet_resshift/       Datasets, models, trainers, metrics, and utilities
```

## Installation

Python 3.10 or newer is recommended. Install a CUDA-compatible PyTorch build,
then install the remaining dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Prepare the event-split dataset described in [`docs/DATASET.md`](docs/DATASET.md).
Training and evaluation require the dataset root to be provided by the user;
machine-local paths are not embedded in the release.

## Train Wavelet-ResShift

```bash
DATASET_ROOT=/path/to/nz_wavefield_event_split \
PHYS_GPUS=0,1 \
NPROC=2 \
bash scripts/train_wavelet_resshift_v5.sh
```

The launcher creates a runtime configuration under `outputs/`, starts DDP
training, and evaluates the saved best checkpoint. `outputs/` and all model
weights are ignored by Git.

## Train Baselines

```bash
DATASET_ROOT=/path/to/nz_wavefield_event_split \
bash scripts/run_legacy_baseline.sh edm 0 400

DATASET_ROOT=/path/to/nz_wavefield_event_split \
bash scripts/run_deep_baseline.sh edsr 0 400
```

The retained deep-baseline launcher covers EDSR, MWCNN, and SwinIR;
`scripts/launch_modern_sr_baselines.sh` covers HAT and DRCT.

## Final Ablations

Generate the six paper-facing configurations with:

```bash
python scripts/generate_final_ablation_configs.py
```

The controlled family contains the full model, vanilla spatial ResShift,
no-auxiliary conditioning, uniform subband MSE, no relative-L2, and no
physical-domain L1. The previously explored `t_only` and `xy_only` runs are not
part of the final paper-facing ablation set.

## Evaluation

The release provides entry points for full-field standard metrics, physical
event metrics, inference timing, and repeated stochastic sampling:

```bash
python scripts/evaluate_wdm_paper_metrics.py --help
python scripts/evaluate_ablation.py --help
python scripts/evaluate_ablation_physical.py --help
python scripts/benchmark_inference.py --help
python scripts/evaluate_repeated_sampling.py --help
```

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for the evaluation
protocol and [`MODEL_WEIGHTS.md`](MODEL_WEIGHTS.md) for the external checkpoint
policy.
