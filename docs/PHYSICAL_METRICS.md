# Physical Wavefield Evaluation Metrics

## Scope

The final evaluation operates on decoded full-resolution physical wavefields,
not normalized training tensors. Metrics are computed independently for `Vx`,
`Vy`, and `Vz` for every sample and are then averaged per component and across
all three components.

The metric implementation is model-independent so that Bicubic interpolation,
EDM, FNO, U-Net, and Wavelet-ResShift predictions can be evaluated with the
same definitions.

The repository contains two explicitly named evaluation protocols:

- The general evaluator in `wavelet_resshift/evaluation/physical_metrics.py`
  uses per-sample HR ranges and per-sample CSI thresholds for diagnostic
  single-model analysis.
- The paper-comparison evaluator in
  `wavelet_resshift/evaluation/wdm_metrics.py` uses one fixed global
  amplitude range and global P90/P95/P99 thresholds for all methods. The
  completed 1,265-sample results in
  `results/metrics/wdm_paper/` use this second protocol.

## Architecture

The physical metric definitions live in
`wavelet_resshift/evaluation/physical_metrics.py`. The module accepts NumPy
arrays in `H x W x C` format and has no dependency on model construction,
checkpoints, datasets, or CUDA.

`scripts/evaluate_nz_wavelet_resshift.py` remains responsible for checkpoint
loading, full-field reconstruction, sample selection, aggregation, and JSON
serialization. It imports the shared physical metric module instead of
maintaining duplicate metric formulas.

The training-time module `wavelet_resshift/utils/metrics.py` remains unchanged.
This preserves the established normalized-tensor and masked-metric behavior
used by existing training runs.

The two protocols must not be mixed when comparing numerical values. The
WDM-paper protocol is the authoritative source for the five-model table in the
main README.

## Metric Definitions

For a predicted component field `p` and HR reference field `y`, the evaluator
reports the following metrics.

| JSON field | Definition |
| --- | --- |
| `mse` | Mean squared error, `mean((p - y)^2)` |
| `mae` | Mean absolute error, `mean(abs(p - y))` |
| `rmse` | Root mean squared error, `sqrt(mse)` |
| `psnr` | Peak signal-to-noise ratio using the HR range `max(y) - min(y)` |
| `ssim` | Standard structural similarity from `skimage.metrics.structural_similarity`, using the HR range |
| `corr` | Pearson correlation coefficient over all spatial samples |
| `std_ratio` | Ratio between predicted and HR spatial standard deviations |
| `spectral_low` | Relative power-spectrum error for normalized radial frequency below `0.15` |
| `spectral_mid` | Relative power-spectrum error for normalized radial frequency from `0.15` to below `0.30` |
| `spectral_high` | Relative power-spectrum error for normalized radial frequency at or above `0.30` |
| `csi_005` | Critical Success Index at 5% of the HR absolute-amplitude peak |
| `csi_010` | Critical Success Index at 10% of the HR absolute-amplitude peak |
| `csi_020` | Critical Success Index at 20% of the HR absolute-amplitude peak |

## Critical Success Index

Wavefields are signed continuous quantities, so event masks are defined using
absolute amplitude. For threshold fraction `f`, the physical threshold is

`tau = f * max(abs(y))`.

The predicted and reference event masks are

`abs(p) >= tau` and `abs(y) >= tau`,

respectively. The Critical Success Index is

`CSI = TP / (TP + FP + FN)`.

The command-line option `--csi-thresholds` accepts one or more fractional
thresholds and defaults to `0.05 0.10 0.20`. Threshold values must be strictly
between zero and one and use whole percentage-point increments. Each output
JSON records the configured fractions and the fact that they are relative to
the per-sample, per-component HR peak.

For a zero-amplitude HR field, CSI is `1.0` when the prediction is also zero
within numerical tolerance and `0.0` otherwise. This keeps the JSON standards
compliant and avoids undefined or non-finite output values.

## Degenerate Inputs

- Identical non-constant fields have zero MSE, MAE, and RMSE, infinite
  mathematical PSNR, and SSIM equal to one. JSON output uses a finite PSNR
  ceiling derived from machine precision so that serialization remains
  standards compliant.
- A constant HR field has zero dynamic range. PSNR is reported as zero unless
  the fields are identical; SSIM uses a numerically safe data range.
- Correlation is zero when either field has negligible standard deviation.
- Standard-deviation ratio is zero when the HR standard deviation is
  negligible.
- Inputs must have identical `H x W x C` shapes, spatial dimensions of at
  least `3 x 3`, and only finite values. Invalid inputs raise a descriptive
  `ValueError` before aggregation.

## Output Structure

The evaluator preserves the existing `metrics` object with summaries for
`Vx`, `Vy`, `Vz`, and `all_channels`. It adds the new metric fields without
renaming existing fields. The same shared metric set is also used for optional
frame-regime summaries.

The JSON metadata includes a `metric_configuration` object describing the
SSIM implementation, PSNR data range, spectral bands, CSI threshold fractions,
and CSI event-mask convention.

## Verification

The implementation is verified with temporary synthetic arrays before release:

1. Identical non-constant fields produce perfect SSIM, correlation, and CSI,
   with zero pointwise and spectral errors.
2. A missed HR event produces CSI equal to zero.
3. A known overlap pattern produces the analytical CSI value.
4. Invalid shapes, non-finite values, and invalid CSI thresholds are rejected.
5. The existing evaluation script imports successfully and exposes the new
   threshold argument without loading a checkpoint.

The general 500-sample result file remains unchanged. The completed full-test
WDM-paper result is stored separately in
`results/metrics/wdm_paper/wdm_eval_results.json` and
`results/metrics/wdm_paper/bicubic_results.json`, with per-sample arrays in
the same directory.
