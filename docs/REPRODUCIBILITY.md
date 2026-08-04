# Reproducibility Protocol

## Authoritative Experiment Identity

- Registry/trainer name: `WaveletResshiftV4`
- Network target: `models.resshift.models.wavefront_v5.UNetModelSwinWaveletV5`
- Parameters: 50.851248 million
- Spatial scale: 4× per axis
- Diffusion steps: 15
- Training epochs: 410
- Random seed: 42
- Distribution: two-process DistributedDataParallel

The name `WaveletResshiftV4` is retained for trainer compatibility; the network itself is the V5 architecture with bottleneck wavefront attention and timestep-gated directional bias.

`results/metadata/training_config_exact.yaml` is the unchanged configuration snapshot written by the completed run. It contains the original machine paths for provenance. `configs/nz_wavefield_wavelet_resshift_xyz_4x_v5_f5to59.yaml` contains the same model and optimization settings with portable paths.

## Environment

1. Create a clean Python environment.
2. Install a CUDA-compatible PyTorch build.
3. Install `requirements.txt`.
4. Confirm that `torch.cuda.device_count()` reports at least two visible devices for the released DDP setup.

## Training

```bash
DATASET_ROOT=/absolute/path/to/nz_wavefield_xyz_4x_eventsplit_aligned_offset2_f5to59_seed42 \
SOURCE_INFO_PATH=/absolute/path/to/source_information.txt \
PHYS_GPUS=0,1 \
NPROC=2 \
bash scripts/train_wavelet_resshift_v5.sh
```

The launcher creates a timestamped output directory, writes a runtime configuration containing local absolute paths, runs DDP training, and then evaluates 500 deterministic held-out samples.

## Evaluation

```bash
python scripts/evaluate_nz_wavelet_resshift.py \
  --run /absolute/path/to/completed/run \
  --checkpoint best_model.pth \
  --num-samples 500 \
  --output physical_metrics_test500.json
```

The released report used inference seed 42 and deterministic evenly spaced selection of 500 samples from the held-out test split. It includes patch reconstruction, decoding to physical units, and full-field metrics.

## Figure Reproduction

The plotting pipeline requires the four learned-model run directories and their checkpoints. Bicubic is calculated directly from native LR data and has no checkpoint.

```bash
python scripts/plot_wavefield_horizontal_comparisons.py \
  --edm-run /absolute/path/to/nz_wavefield_edm_xyz_4x_f5to59 \
  --fno-run /absolute/path/to/nz_wavefield_fno2d_xyz_4x_highmodes_f5to59_20260729_095631 \
  --unet-run /absolute/path/to/nz_wavefield_unet2d_xyz_4x_f5to59 \
  --wavelet-run /absolute/path/to/nz_wavefield_wavelet_resshift_xyz_4x_v5_f5to59_20260729_033341
```

Each run directory must contain `config.yaml` and `best_model.pth`. The four explicit run arguments allow newly trained timestamped directories to replace the archived defaults without editing source code. Model-based checkpoint backup paths are listed in `MODEL_WEIGHTS.md`; integrity values are stored in the backup-wide `SHA256SUMS` manifest.

Both scripts default to `assets/topo_coordintaes_NZL_utm.dat`. The final figures use:

- Native LR shown on its original `50 × 37` grid
- HR and reconstructions shown at `200 × 148`
- Absolute error `|prediction − HR|`
- Signed red-white-blue wavefield colors
- Non-negative error colors
- Projected x/y coordinates converted from metres to kilometres

## Integrity Checks

Before comparing new output with the release:

1. Verify the checkpoint against the backup-wide `SHA256SUMS` integrity manifest.
2. Confirm that the dataset event-split manifest matches the intended split.
3. Confirm frames 5–59 and three physical channels.
4. Confirm `UNetModelSwinWaveletV5` is the instantiated target.
5. Record GPU model, PyTorch/CUDA versions, batch size, and any schedule overrides.

Small metric differences may result from GPU kernels and library versions. Changes to the event split, normalization statistics, source metadata, or diffusion schedule are different experiments and must not be reported as exact reproductions.
