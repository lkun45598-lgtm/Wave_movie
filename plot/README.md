# Bohai plotting and paper-figure utilities

This folder contains plotting scripts and selected outputs for the Bohai
same-grid sparse-mask reconstruction experiments.

## Canonical Script

- `bohai_multimodel_compare.py`: current multi-model comparison script. It
  loads model predictions, computes MAE/RMSE/PSNR/SSIM/rel2/HIMSE/CSI, writes
  paper-block comparison figures, and can generate LaTeX-style radial
  error-energy spectra.
- `make_bohai_experiment_table.py`: converts the multi-model metrics summary
  into paper-comparison CSV tables.

## Current Output Directories

- `bohai_multimodel_compare_expanded_outputs/`: latest multi-model metric
  outputs and selected comparison figures.
- `bohai_multimodel_compare_latex_spectrum_refstyle2/`: current LaTeX-style
  radial spectrum figures and `.tex` exports for `Vx`, `Vy`, `Vz`, and
  velocity magnitude on `S1_TTTZ_000050`.
- `bohai_experiment_tables/`: compact paper-comparison CSV tables for all-field
  and active-missing scopes.

## Intermediate Output Directories

Several directories in this folder are retained as local visual-design
experiments, smoke tests, or color-map trials. Examples include
`*_smoke*`, `*_magma`, `*_greys`, `*_reds`, `*_cividis`, `*_ylorrd`,
`*_contrast_outputs`, and earlier `*_refstyle` folders. They are useful for
tracking figure-design iterations but should not be treated as the canonical
paper result unless explicitly referenced.

## Current Figure Convention

The current paper-block comparison focuses on:

- sparse observation / interpolation anchor / model prediction / HR target;
- absolute error maps where the error is `prediction - HR`;
- consistent field colorbars for physical velocity values;
- separate error colorbars for residual maps;
- selected models: EDSR, FNO, UNet2D, Swin Transformer, ResShift, with the full
  metrics table also including M2NO2d, MWT2d, Galerkin Transformer, SwinIR, and
  Temporal3DUNet.

Frequency plots are diagnostic radial error-energy spectra. They should be
described as representative spectrum diagnostics, not as proof of recovery
beyond the sparse-grid sampling limit.
