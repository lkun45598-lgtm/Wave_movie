# Main-Model Figure Refresh Design

## Objective

Redraw every result figure that contains a Wavelet-ResShift prediction using
the paper's authoritative main checkpoint:

`outputs/ablation/c2_no_wavefront_20260808_074238/best_model.pth`

The refresh changes the prediction source and the physical terminology in the
figures. It does not retrain any model, alter reported metric values, or change
the selected baseline checkpoints.

## Scope

The refresh covers every paper result graphic derived from Wavelet-ResShift
outputs, including spatial reconstruction and error maps, multi-frame
snapshots, point displacement traces and spectra, waveform misfit and
correlation diagnostics, spatial error spectra, and peak-displacement maps and
scatter plots. Architecture diagrams and other graphics that do not contain a
model prediction are outside the scope.

## Authoritative Inputs

- Wavelet-ResShift predictions come only from the C2 `c2_no_wavefront`
  checkpoint above and its saved `config.yaml`.
- Existing approved baseline predictions remain unchanged.
- The held-out event split, frame indices, spatial grids, normalization,
  inverse normalization, and plotting examples remain unchanged unless a
  figure cannot be reproduced from its recorded metadata.
- Full-event diagnostics use the saved physical-time sequence at a 4 s frame
  interval. The model still reconstructs each snapshot independently.

## Data Flow

The C2 checkpoint is evaluated once for each event volume needed by the
figures. Its decoded displacement predictions are saved in a canonical cache
with checkpoint identity, configuration path, event name, frame indices,
component order, spatial coordinates, and time interval. Plotting scripts then
combine this C2 cache with the existing baseline caches. They must not silently
fall back to the former Wavelet-ResShift run or reuse a cache whose recorded
checkpoint identity differs from C2.

New graphics are first written to a separate refresh directory. The manuscript
paths are updated, or validated files are copied into the paths already used by
the manuscript, only after all checks pass.

## Physical Terminology

All fields are three-component displacement responses. Figure text and labels
use the following conventions:

- components: $u_x$, $u_y$, and $u_z$;
- displayed displacement amplitude and absolute error: mm;
- peak vector displacement: PGD, in mm;
- sampled time of peak displacement: $T_{\mathrm{PGD}}$, in s;
- waveform traces: displacement rather than velocity;
- coarse/fine frames: values at the same physical time.

Legacy labels such as velocity, mm/s, PGV, and TPGV must not appear inside the
new images or their manuscript captions. Multiplication by 1000 is retained
only where the decoded physical values are in metres and the plot converts them
to millimetres.

## Figure Outputs

The complete refresh includes:

1. the ten-model mapped spatial reconstruction and its absolute-error figure;
2. the Wavelet-ResShift multi-frame reconstruction/error montage;
3. representative point/component displacement traces and spectra;
4. full-event displacement traces, EM/PM, NCC-distance, and related waveform
   diagnostics used by the manuscript;
5. PGD maps, logarithmic PGD residuals, $T_{\mathrm{PGD}}$ maps, timing-error
   maps, and PGD/$T_{\mathrm{PGD}}$ scatter diagnostics;
6. spatial error-energy spectra containing Wavelet-ResShift.

Unused experimental graphics may be regenerated for consistency, but only
figures referenced by the manuscript are required for manuscript completion.

## Validation

Before any refreshed graphic replaces a manuscript asset:

- the C2 checkpoint and configuration must exist and load successfully;
- cache metadata must resolve to the exact C2 checkpoint;
- C2 output, HR reference, and baseline fields must share event, frame, grid,
  and component ordering;
- decoded values must be finite and have the expected `[T,H,W,3]` or
  `[H,W,3]` shape;
- the new Wavelet-ResShift panel must be numerically derived from the C2 cache;
- a text and source scan must find no legacy physical labels in the refreshed
  figures or captions;
- representative PNG files must be visually inspected for clipped labels,
  inconsistent colour scales, missing map layers, and unreadable legends;
- the manuscript must compile after its figure assets are switched.

If a baseline cache fails alignment, the affected figure is stopped and
reported rather than interpolating or silently substituting a different
sample. Existing figure assets remain recoverable until the refresh is
validated.

