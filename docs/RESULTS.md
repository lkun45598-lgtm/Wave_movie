# Results and Figure Interpretation

## Quantitative Evaluation

`results/metrics/physical_metrics_test500.json` is the final physical-space report for 500 held-out full fields. The primary aggregate values are:

| Scope | PSNR (dB) | Correlation | RMSE | Standard-deviation ratio |
|---|---:|---:|---:|---:|
| All channels | 35.3965235 | 0.8952526 | 6.6737027 × 10⁻⁴ | 0.8141789 |
| `Vy` | 35.9019749 | 0.9157452 | 5.3847832 × 10⁻⁴ | 0.8199508 |

The standard-deviation ratio measures reconstructed amplitude variability relative to HR. Values below one indicate that the reconstruction is smoother or lower-amplitude on average than the reference.

## Full-Test WDM-Paper Comparison

The completed paper-style evaluation covers all 1,265 held-out samples in
decoded physical space and averages each metric over `Vx`, `Vy`, and `Vz`.
`WDM-paper` refers to the metric protocol, not an additional model.

| Method | MAE | RMSE | PSNR | SSIM | CSI | HIMSE | Spectral error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 0.002060 | 0.004734 | 29.303 | 0.6746 | 0.1944 | 6.22 × 10⁻⁴ | 1.0011 |
| EDM | 0.000349 | 0.000932 | 43.755 | 0.9593 | 0.4618 | 5.73 × 10⁻⁵ | 0.6010 |
| FNO | 0.000552 | 0.001493 | 39.546 | 0.9017 | 0.0823 | 1.42 × 10⁻⁴ | 1.3252 |
| U-Net | 0.000342 | 0.001017 | 43.009 | 0.9593 | 0.3781 | 7.88 × 10⁻⁵ | 0.8920 |
| **Wavelet-ResShift v5** | **0.000267** | **0.000668** | **46.458** | **0.9726** | **0.5633** | **2.40 × 10⁻⁵** | **0.4319** |

The machine-readable summaries are
`results/metrics/wdm_paper/wdm_eval_results.json` and
`results/metrics/wdm_paper/bicubic_results.json`. Per-sample values for all
five methods are stored in `results/metrics/wdm_paper/per_sample_*.npz`.

## Five-Model Qualitative Figure

`results/figures/S1.HNCZ_Vy_frame30_five_model_qualitative_horizontal.png` uses case `S1.HNCZ`, component `Vy`, frame 30 (`t = 120 s`). It contains:

- Native LR input on the original `50 × 37` grid
- Bicubic interpolation generated from native LR
- EDM reconstruction
- FNO reconstruction
- U-Net reconstruction
- Wavelet-ResShift reconstruction
- Absolute error panels computed against the HR reference

The figure's companion JSON records model labels, coordinates, color conventions, checkpoint metadata, and rendering settings.

## Five-Frame Wavelet-ResShift Figure

`results/figures/S1.HNCZ_Vy_wavelet_resshift_frames10-20-30-40-50_horizontal.png` shows:

| Frame | Physical time |
|---:|---:|
| 10 | 40 s |
| 20 | 80 s |
| 30 | 120 s |
| 40 | 160 s |
| 50 | 200 s |

The rows are native LR, HR reference, Wavelet-ResShift reconstruction, and absolute error. These columns are separate same-time reconstructions; they do not demonstrate future temporal prediction.

## Coordinate and Color Conventions

- x and y are projected coordinates in kilometres.
- The topographic context is read from `assets/topo_coordintaes_NZL_utm.dat`.
- Wavefields use a signed red-white-blue color convention centered at zero.
- Error panels show the non-negative absolute difference.
- The LR panel uses nearest-neighbour display rendering to preserve its native-grid character; HR and reconstructed panels use display interpolation only.
