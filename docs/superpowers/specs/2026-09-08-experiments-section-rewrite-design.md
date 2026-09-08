# Experiments-section rewrite design

## Scope

Rewrite the manuscript's experiments and results section for the selected
single-frame `c2_no_wavefront` Wavelet-ResShift model. Innovation claims and
method redesign are outside this edit.

## Evidence policy

- Use the same 1,265 snapshots from 23 held-out events throughout.
- Preserve the author-designated main-result value `PGV_r = 0.9383`.
- Copy the complete Wavelet-ResShift row in every ablation table directly
  from the baseline tables, so the main-model results are identical across
  the baseline and ablation sections.
- Use the completed single-pass C2-centred evaluation for the six new
  ablation variants.
- Do not compute ablation percentage changes by mixing the designated
  `PGV_r = 0.9383` with the separate C2-centred evaluation output.
- Describe `nw_spatial` as a complete wavelet-formulation ablation: replace
  Haar-domain joint-subband ResShift by spatial-domain ResShift and remove the
  wavelet-weighted MSE and wavelet relative-L2 objectives, while retaining the
  same auxiliary inputs, diffusion schedule and physical-domain composite
  reconstruction loss. This supports a system-level wavelet contribution,
  not an isolated claim about Haar alone.
- State limitations explicitly and do not turn correlation metrics into
  claims of unbiased peak-amplitude recovery or solver acceleration.

## Section structure

1. Data, split, training and full-field inference protocol.
2. Baseline coverage and fair-comparison scope.
3. Spatial reconstruction and high-amplitude results.
4. Spectrum, waveform, PGV and sampled peak-time results.
5. Strong-amplitude overlap and full-field consistency.
6. Wavelet-domain efficiency and convergence, using only recorded results.
7. Component ablations with a numerical table for the six completed variants.
8. Repeated sampling and uncertainty diagnostics, clearly separating sample
   diversity from calibrated uncertainty.
9. Evidence scope and limitations.

The temporal-input experiment will be removed from the main experiments
section because the selected study is single-frame input and single-frame
output.

## Ablation interpretation

The ablation narrative will be organized by scientific function rather than
by listing modules. It will test: (i) the complete wavelet-domain pipeline,
(ii) spatial/time/source conditioning, (iii) the physical-domain composite
loss, (iv) wavelet-subband weighting and relative-L2, and (v) phase,
coherence and polarization regularization. The text will distinguish large,
moderate and small contributions and will not claim that every term is an
independent innovation.

## Validation

After editing, scan all experiment files for stale placeholders and metric
conflicts, verify every reported ablation value against the merged JSON
artifacts, and compile the LaTeX manuscript if the local toolchain is
available.
