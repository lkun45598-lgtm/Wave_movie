# Bohai XYZ Sparse-Mask 2x Baseline Partition

This directory is an isolated config partition for the same-grid Bohai sparse reconstruction task.
It does not overwrite the existing Vz, 4x, or ResShift experiment configs.

## Task

- Dataset: `/data/Bohai_Sea/process_data_sparsemask_2x`
- Input: 5 temporal frames of `Vx_sparse,Vx_interp,Vy_sparse,Vy_interp,Vz_sparse,Vz_interp,mask_observed`
- Input channels: `35`
- Output: center-frame `Vx,Vy,Vz`
- Spatial shape: `200 x 150`; training patch: `64 x 64`
- Loss mask: `active_missing` using center-frame `mask_observed` channel `20`
- Known-point constraint: center sparse channels `[14,16,18]`, mask channel `20`

## Generated Baselines

- `UNet2d`: `bohai_xyz_sparsemask2x_unet2d_200ep.yaml`; status `ready`; log `/data1/user/lz/wave_movie/testouts/baselines_xyz_sparsemask2x/unet2d`
- `Temporal3DUNet`: `bohai_xyz_sparsemask2x_temporal3dunet_200ep.yaml`; status `ready`; log `/data1/user/lz/wave_movie/testouts/baselines_xyz_sparsemask2x/temporal3dunet`
- `EDSR`: `bohai_xyz_sparsemask2x_edsr_restoration_200ep.yaml`; status `ready`; log `/data1/user/lz/wave_movie/testouts/baselines_xyz_sparsemask2x/edsr_restoration`
- `SwinIR`: `bohai_xyz_sparsemask2x_swinir_restoration_200ep.yaml`; status `ready`; log `/data1/user/lz/wave_movie/testouts/baselines_xyz_sparsemask2x/swinir_restoration`
- `FNO2d`: `bohai_xyz_sparsemask2x_fno2d_modes24_200ep.yaml`; status `dry_run_required`; log `/data1/user/lz/wave_movie/testouts/baselines_xyz_sparsemask2x/fno2d_modes24`
- `M2NO2d`: `bohai_xyz_sparsemask2x_m2no2d_200ep.yaml`; status `dry_run_required`; log `/data1/user/lz/wave_movie/testouts/baselines_xyz_sparsemask2x/m2no2d`
- `Galerkin_Transformer`: `bohai_xyz_sparsemask2x_galerkin_transformer_200ep.yaml`; status `dry_run_required`; log `/data1/user/lz/wave_movie/testouts/baselines_xyz_sparsemask2x/galerkin_transformer`
- `MWT2d`: `bohai_xyz_sparsemask2x_mwt2d_200ep.yaml`; status `dry_run_required`; log `/data1/user/lz/wave_movie/testouts/baselines_xyz_sparsemask2x/mwt2d`
- `Swin_Transformer`: `bohai_xyz_sparsemask2x_swin_transformer_200ep.yaml`; status `dry_run_required`; log `/data1/user/lz/wave_movie/testouts/baselines_xyz_sparsemask2x/swin_transformer`

## Deferred / Needs Adapter

- `SRNO`: `needs_adapter`. SRNO has a residual grid_sample path that assumes input/output channel counts match; 35->3 needs an adapter.
- `HiNOTE`: `needs_adapter`. HiNOTE residual grid_sample path assumes input/output channel counts match; 35->3 needs an adapter.
- `DDPM`: `phase2_diffusion`. Diffusion baselines are slower and should be configured after deterministic baseline dry-runs.
- `SR3`: `phase2_diffusion`. Diffusion baselines are slower and should be configured after deterministic baseline dry-runs.
- `MG-DDPM`: `phase2_diffusion`. Diffusion baselines are slower and should be configured after deterministic baseline dry-runs.
- `ReMiG`: `phase2_diffusion`. Diffusion baselines are slower and should be configured after deterministic baseline dry-runs.

## Commands

Validate generated YAML and key sparse-mask fields:

```bash
python Ocean-Agent-SDK_core/scripts/check_bohai_xyz_sparsemask2x_baselines.py
```

Dry-run model construction and forward shapes:

```bash
conda run -n pytorch python Ocean-Agent-SDK_core/scripts/check_bohai_xyz_sparsemask2x_baselines.py --dry-run
```

Run sanity training for one model:

```bash
Ocean-Agent-SDK_core/scripts/run_bohai_xyz_sparsemask2x_baseline_sanity.sh unet2d 0
```

Run full training for one model:

```bash
Ocean-Agent-SDK_core/scripts/run_bohai_xyz_sparsemask2x_baseline_full.sh unet2d 0
```
