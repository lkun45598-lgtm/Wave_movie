# Wave Movie New

This is a cleaned working copy for Bohai wavefield reconstruction experiments.
The current main line is no longer sparse-observation inpainting. It starts from
data degradation and asks a simpler question first:

```text
HR wavefield -> physically reasonable LR generation -> interpolation/upsampling baseline -> model reconstruction
```

The legacy sparse-mask setup is kept only as reference documentation under
`legacy_sparsemask_results/`.

## What Is Included

- `Ocean-Agent-SDK_core/scripts/preprocess_bohai_wave_xyz.py`
  - Converts Bohai AVS X/Y/Z wave snapshots into the OceanNPY layout.
  - Supports non-sparse LR generation with `block_mean`, `point`, and
    `anti_alias_point`.
  - Still contains `sparse_mask` for legacy reproducibility, but it should not
    be the default path for new experiments.
- `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/`
  - Core training framework, datasets, trainers, losses, and model definitions.
  - Despite the directory name, it can train ordinary LR-to-HR SR when LR/HR
    variables are configured as `Vx/Vy/Vz`.
- `Ocean-Agent-SDK_core/configs/bohai_xyz_4x/`
  - Existing non-sparse Bohai XYZ 4x training configs used as a starting point.
- `plot/`
  - Core plotting and spectral-analysis scripts copied from the previous repo.
- `tools/`
  - New lightweight scripts for inspecting data degradation before training.

## What Is Not Included

- No large `testouts/` checkpoints or prediction arrays.
- No PPT/PDF/reference screenshots.
- No temporary smoke/style plotting output directories.
- No Python cache directories.

## Recommended First Step: Inspect Data Degradation

Before training another model, compare how different LR generation methods alter
the wavefield:

```bash
cd /data1/user/lz/wave_movie_new
python tools/compare_bohai_downsample_methods.py \
  --source-root /data/Bohai_Sea/To_ZGT_wave_movie \
  --output-dir outputs/downsample_preview_scale4 \
  --scale 4 \
  --methods block_mean point anti_alias_point \
  --max-samples 3 \
  --component Vz
```

This creates:

- HR field.
- LR field upsampled back to HR size.
- Absolute error map.
- `metrics.csv` with RMSE, MAE, PSNR, and SSIM if `skimage` is available.

Use this first to decide whether `point`, `anti_alias_point`, or `block_mean`
is the most scientifically reasonable degradation for the target experiment.

## Full Non-Sparse Preprocessing

After selecting a degradation method, generate the full OceanNPY dataset:

```bash
python Ocean-Agent-SDK_core/scripts/preprocess_bohai_wave_xyz.py \
  --source-root /data/Bohai_Sea/To_ZGT_wave_movie \
  --output-root /data/Bohai_Sea/process_data_antialias_point_4x \
  --scale 4 \
  --downsample-method anti_alias_point \
  --train-ratio 0.8 \
  --valid-ratio 0.1 \
  --workers 8 \
  --overwrite
```

For quick smoke tests:

```bash
python Ocean-Agent-SDK_core/scripts/preprocess_bohai_wave_xyz.py \
  --source-root /data/Bohai_Sea/To_ZGT_wave_movie \
  --output-root outputs/smoke_process_data_antialias_point_4x \
  --scale 4 \
  --downsample-method anti_alias_point \
  --max-cases 2 \
  --max-frames 5 \
  --workers 2 \
  --overwrite
```

## Current Experiment Boundary

The old sparse-mask task was:

```text
same-grid sparse observations + interpolation + mask -> full HR field
```

The new intended task is:

```text
lower-resolution wavefield grid -> full-resolution wavefield grid
```

This means the default LR variables should be:

```yaml
lr_dyn_vars: [Vx, Vy, Vz]
hr_dyn_vars: [Vx, Vy, Vz]
sample_factor: 2 or 4
upscale_factor: 2 or 4
```

Do not use these sparse-mask channels for the new main experiment:

```yaml
Vx_sparse, Vx_interp, Vy_sparse, Vy_interp, Vz_sparse, Vz_interp, mask_observed
```

They are only for reproducing the previous inpainting-style study.
