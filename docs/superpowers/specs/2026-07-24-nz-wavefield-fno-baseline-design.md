# NZ Wavefield FNO Baseline Design

## Objective

Train and evaluate a standard four-GPU FNO2d baseline on the existing NZ
coarse-grid-to-fine-grid wavefield dataset. The result must be directly
comparable with the existing ResShift, EDSR, UNet2d, and SwinIR experiments.

## Experimental Scope

- Dataset: `/data/Wavefield-modeling/nz_wavefield_xyz_4x_full`.
- Inputs and targets: joint `Vx`, `Vy`, and `Vz` prediction.
- Spatial mapping: `50 x 37` coarse grid to `200 x 148` fine grid (4x).
- Split and frame limit: reuse the existing train/valid/test split and
  `max_frame: 80` used by the current comparison.
- Normalization: PGN, fitted from the training split by the existing data
  pipeline.
- Training: 300 epochs with four-GPU DDP, batch size 4 per rank and global
  batch size 16.
- Output: a new output directory; existing baseline checkpoints and results
  must not be overwritten.

## Model and Optimization

Use the repository's existing `FNO2d` implementation without changing model
source code. The model uses five spectral blocks, 4x spectral/spatial
upsampling, and joint three-channel prediction. Initial modes and widths match
the repository's established 4x FNO baseline:

- modes per block: `[15, 12, 9, 9, 9]` in both spatial dimensions;
- layers: `[16, 24, 24, 32, 32]`;
- fully connected width: 128;
- optimizer: AdamW, learning rate `1e-3`, weight decay `1e-3`;
- loss: `L1 + 0.05 * gradient_L1 + 0.05 * high_frequency_FFT_L1`;
- StepLR: step 150, gamma 0.5, aligned with the 300-epoch NZ baselines.

FNO trains on full fields rather than patches. Patch training would change the
Fourier domain seen by the operator and remove the global spectral context that
the baseline is intended to test.

## Execution and Outputs

Create `configs/nz_wavefield_fno2d_xyz_4x.yaml` and a launcher matching the
existing NZ ResShift convention: `run_nz_fno2d_xyz_4gpu.sh`. The launcher uses
physical GPUs `3,4,5,7`, copies the source configuration into a timestamped
output directory, rewrites only that copy's output paths, sets the established
NCCL environment variables, and invokes `main_ddp.py` through four-rank
`torchrun`. First run configuration and CPU model-shape checks, then run a
short four-GPU DDP smoke check. Start the full training only after those checks
pass.

Write training artifacts to a timestamped directory named
`outputs/nz_wavefield_fno2d_xyz_4x_YYYYMMDD_HHMMSS`, including the resolved
configuration, `train.log`, `training.log`, best checkpoint, periodic
checkpoint, built-in test metrics, and `test_samples.npz`. This prevents a new
run from overwriting an earlier FNO experiment and matches the completed NZ
ResShift launch pattern.

## Evaluation

Report physical-space PSNR, RMSE, correlation, and prediction-to-HR standard
deviation ratio for each component and their aggregate. Use the same test split
and normalization/decode path as the existing baselines. Record parameter
count, effective global batch size, optimizer updates, and wall-clock training
time so the paper does not equate equal epochs with equal compute.

## Failure Handling

- Do not fall back to CPU for the full training if CUDA or NCCL is unavailable.
- Preserve logs and the resolved configuration on training failure.
- Do not edit FNO, dataset, trainer, or existing baseline source code merely to
  bypass a failed smoke check; diagnose the failure first.
- Resume only from a checkpoint produced by this experiment.

## Validation Criteria

The experiment is valid when the FNO output shape is `[B, 200, 148, 3]`, all
four DDP ranks participate, the loss is finite, the 300 epochs finish, the best
checkpoint can be loaded, and metrics are computed from decoded physical-space
predictions on the intended test split.

## Change Boundary and Rollback

Only the new design document, implementation plan, FNO configuration, FNO
launcher, and FNO-specific evaluation glue may be added or modified. Existing
model and trainer implementations remain unchanged. Rollback consists of
removing only those new files; all generated artifacts stay isolated under a
timestamped output directory.
