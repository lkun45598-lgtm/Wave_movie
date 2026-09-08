# Experiments-section rewrite design

## Scope

Rewrite the manuscript's experiments and results section for the selected
single-frame `c2_no_wavefront` Wavelet-ResShift model. Innovation claims and
method redesign are outside this edit.

## Evidence policy

- Use the same 1,265 snapshots from 23 held-out events throughout.
- Treat the reconstructed fields as three-component surface-displacement
  responses reported in millimetres. Replace the previous velocity/PGV
  terminology by displacement/PGD terminology throughout the manuscript.
- Preserve the author-designated peak-map correlation value `PGD_r = 0.9383`.
  The numerical value is unchanged because the existing implementation
  already takes the temporal maximum of the three-component field magnitude;
  only its physical interpretation changes from PGV to PGD.
- Copy the complete Wavelet-ResShift row in every ablation table directly
  from the baseline tables, so the main-model results are identical across
  the baseline and ablation sections.
- Use the completed single-pass C2-centred evaluation for the six new
  ablation variants.
- Do not compute ablation percentage changes by mixing the designated
  `PGD_r = 0.9383` with the separate C2-centred evaluation output.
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
4. Spectrum, waveform, PGD and sampled peak-displacement-time results.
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

## Simulation and quantity semantics

The problem formulation will state that SPECFEM3D independently generates
the native coarse- and fine-grid solutions using the spectral-element method.
Both simulations use the same elastic medium, vertical unit-impulse point
force and physical boundary setup; the top boundary is a free surface, the
side and bottom boundaries are absorbing, and attenuation is disabled. The
active difference is horizontal mesh density together with the associated
numerical time step and resolvable shortest period. After output-index
alignment, each coarse/fine pair represents the same physical time.

The learning target is the three-component displacement response extracted
on the top surface. Under the vertical point force, the components correspond
to $G_{xz}$, $G_{yz}$ and $G_{zz}$. Saved outputs span 400 s with 100 frames at
4 s intervals. All reported displacement amplitudes use millimetres. Because
the forcing is a unit impulse rather than a calibrated finite-earthquake
source, the manuscript will call these quantities displacement responses and
will not interpret them as absolute shaking from a specified earthquake
magnitude.

## Validation

After editing, scan all experiment files for stale placeholders and metric
conflicts, verify every reported ablation value against the merged JSON
artifacts, and compile the LaTeX manuscript if the local toolchain is
available.
