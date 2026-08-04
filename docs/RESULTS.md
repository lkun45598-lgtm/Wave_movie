# Results and Figure Interpretation

## Quantitative Evaluation

`results/metrics/physical_metrics_test500.json` is the final physical-space report for 500 held-out full fields. The primary aggregate values are:

| Scope | PSNR (dB) | Correlation | RMSE | Standard-deviation ratio |
|---|---:|---:|---:|---:|
| All channels | 35.3965235 | 0.8952526 | 6.6737027 × 10⁻⁴ | 0.8141789 |
| `Vy` | 35.9019749 | 0.9157452 | 5.3847832 × 10⁻⁴ | 0.8199508 |

The standard-deviation ratio measures reconstructed amplitude variability relative to HR. Values below one indicate that the reconstruction is smoother or lower-amplitude on average than the reference.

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
