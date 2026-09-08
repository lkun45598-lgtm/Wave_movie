# Experiments Section Rewrite Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce an evidence-backed experiments section whose baseline descriptions, main-model values, wavelet ablation, efficiency analysis, and citations are internally consistent.

**Architecture:** Keep the existing section order and separate protocol, baseline selection, reconstruction results, geophysical diagnostics, wavelet analysis, and limitations. Use the published baseline tables as the single source for the Wavelet-ResShift reference row, the merged single-pass JSON files for the six ablation variants, and the paired single-GPU efficiency logs for convergence and wall-clock statistics.

**Tech Stack:** LaTeX, BibTeX, JSON metric artifacts, shell-based consistency checks, `latexmk` when available.

---

### Task 1: Complete and qualify baseline citations

**Files:**
- Modify: `JGR_Diffusion_model/main.bib`
- Modify: `JGR_Diffusion_model/sections/4_experiments.tex`

- [x] **Step 1: Add original-method bibliography entries**

Add entries for cubic-convolution interpolation, EDSR, SwinIR, MWCNN, HAT,
and DRCT to `main.bib`. Preserve the existing citation-key capitalization
scheme and include DOI or official proceedings URL where available.

- [x] **Step 2: Rewrite the baseline paragraph by model family**

State that Bicubic is the non-learned interpolation reference; U-Net is the
convolutional encoder--decoder; FNO is the operator-learning reference; EDM is
the pixel-domain diffusion reference; EDSR is a residual CNN; MWCNN is a
wavelet CNN; and SwinIR-, HAT-, and DRCT-style models represent transformer SR.
Use “task-adapted” or “style” for the compact repository implementations and
do not imply that official pretrained architectures were used unchanged.

- [x] **Step 3: State the comparison controls precisely**

Document the common event split, three-component input/output, 400-epoch
budget for learned deterministic baselines, decoded physical-space scoring,
and model-specific batch sizes. Do not claim identical parameter counts,
optimizers, conditioning inputs, or implementations when the configurations
do not support that statement.

### Task 2: Insert the completed wavelet-centred ablation

**Files:**
- Modify: `JGR_Diffusion_model/tables/ablation_results.tex`
- Modify: `JGR_Diffusion_model/sections/4_experiments.tex`

- [x] **Step 1: Replace the design-only table with numerical results**

Use one Wavelet-ResShift reference row followed by `Spatial ResShift`, `No
auxiliary maps`, `No source geometry`, `No structure losses`, `Uniform
wavelet objective`, and `No physical reconstruction loss`. Report RMSE,
SSIM, CSI, HIMSE, spectral error, PGD correlation, and sampled TPGD MAE. Copy
the Wavelet-ResShift row exactly from the baseline tables, including
`PGD_r=0.9383`.

- [x] **Step 2: Define the complete wavelet-formulation ablation**

Describe `Spatial ResShift` as removing Haar DWT/IWT, joint subband
reconstruction, wavelet-weighted MSE, and wavelet relative-L2 while retaining
the auxiliary maps, diffusion schedule, and physical-domain composite loss.
Label the comparison as a complete wavelet-formulation ablation rather than
an isolated Haar-only test.

- [x] **Step 3: Write quantitative attribution text**

Explain that removing the complete wavelet formulation, all conditioning, or
the physical-domain composite term causes the largest deterioration in RMSE
and HIMSE; source geometry has a stronger effect on eventwise PGD-related
diagnostics; the wavelet weighting/relative-L2 objective gives a moderate
gain; and the phase/coherence/polarization regularizers give the smallest but
consistent gain. Avoid percentage calculations that combine incompatible
PGD evaluation records.

- [x] **Step 4: Remove obsolete ablation prose**

Delete references to unfinished runs, the design-only table, joint-mixer
checkpoints, wavefront-attention reverse comparisons, and the temporal-input
experiment from the main experiments section.

### Task 3: Integrate efficiency with the wavelet ablation

**Files:**
- Create: `JGR_Diffusion_model/tables/wavelet_efficiency.tex`
- Modify: `JGR_Diffusion_model/sections/4_experiments.tex`

- [x] **Step 1: Add the paired efficiency table**

Report elapsed time through epoch 400 for both single-GPU runs: 12,927.10 s
for spatial ResShift and 10,507.60 s for wavelet-domain ResShift. Report mean
epoch intervals of 31.79 s and 25.74 s, and epochs to normalized validation
RMSE 0.45 of 400 and 320, respectively.

- [x] **Step 2: Interpret the result within its valid scope**

Report the 18.7% wall-clock reduction and 20% reduction in epochs required to
reach normalized validation RMSE 0.45. State that this is a system-level
comparison between paired spatial- and wavelet-domain ResShift
implementations; it is not an isolated causal estimate for Haar alone and is
not a comparison with the numerical solver runtime.

- [x] **Step 3: Keep stochastic sampling outside the primary results**

Remove the current generic repeated-sampling paragraph from the primary
experiment narrative because the completed eight-member artifact is tied to
the legacy Wavelet-ResShift result row rather than the selected baseline row.
Do not mix those values with the selected main model; retain uncertainty as a
future supplementary update after evaluation of the selected checkpoint.

### Task 4: Validate manuscript consistency

**Files:**
- Verify: `JGR_Diffusion_model/sections/4_experiments.tex`
- Verify: `JGR_Diffusion_model/tables/ablation_results.tex`
- Verify: `JGR_Diffusion_model/tables/wavelet_efficiency.tex`
- Verify: `JGR_Diffusion_model/main.bib`

- [x] **Step 1: Scan for stale text and metric conflicts**

Run:

```bash
rg -n "will be inserted|temporal-input|joint mixers \(existing\)|0\\.91421|AUTHOR CHECK" JGR_Diffusion_model
```

Expected: no unfinished ablation text, no temporal experiment in the primary
results, no `0.91421`, and only simulation-metadata author checks that cannot
be resolved from the repository.

- [x] **Step 2: Check all citation keys**

Extract citation keys from `4_experiments.tex` and confirm each occurs as an
entry in `main.bib`. Expected: no missing baseline citation keys.

- [x] **Step 3: Compile the manuscript**

Run:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

from `JGR_Diffusion_model`. Expected: successful PDF generation with no
undefined citations or references. If `latexmk` is unavailable, run the
available LaTeX/BibTeX toolchain and report that limitation explicitly.

- [x] **Step 4: Review the generated experiment pages**

Confirm that tables fit the page, arrows and units are correct, best values
are bolded consistently, and the baseline and ablation Wavelet-ResShift rows
match exactly.

### Task 5: Correct the physical quantity from velocity to displacement

**Files:**
- Modify: `JGR_Diffusion_model/sections/0_abstract.tex`
- Modify: `JGR_Diffusion_model/sections/1_introduction.tex`
- Modify: `JGR_Diffusion_model/sections/2_preliminary.tex`
- Modify: `JGR_Diffusion_model/sections/3_methodology.tex`
- Modify: `JGR_Diffusion_model/sections/4_experiments.tex`
- Modify: `JGR_Diffusion_model/sections/5_discussion.tex`
- Modify: `JGR_Diffusion_model/sections/6_conclusion.tex`
- Modify: `JGR_Diffusion_model/tables/main_results.tex`
- Modify: `JGR_Diffusion_model/tables/geophysics_metrics.tex`
- Modify: `JGR_Diffusion_model/tables/ablation_results.tex`
- Modify: the included geophysical figure-caption `.tex` files
- Modify: `JGR_Diffusion_model/main.bib`

- [ ] **Step 1: Define the simulated displacement-response task**

Add the three-dimensional elastic displacement equation, the SPECFEM3D
spectral-element solver, the vertical unit-impulse source, free-surface and
absorbing boundaries, disabled attenuation, paired mesh-density setup, and
top-surface extraction of $G_{xz}$, $G_{yz}$ and $G_{zz}$. State that output
indices are aligned to the same physical time and that the saved record has
100 frames at 4 s intervals.

- [ ] **Step 2: Replace velocity semantics across the manuscript**

Replace `velocity field`, `velocity component`, and `ground velocity` with
their displacement-response equivalents. State that displacement amplitudes
and absolute displacement errors are reported in millimetres. Preserve the
existing numerical reconstruction results.

- [ ] **Step 3: Rename peak metrics without changing their values**

Rename PGV to PGD and TPGV-MAE to TPGD-MAE in equations, prose, baseline and
ablation tables, and included figure captions. Preserve `PGD_r=0.9383` and
`TPGD-MAE=1.153 s` because the existing calculation is already the temporal
maximum and argmax of the three-component displacement magnitude.

- [ ] **Step 4: Limit the physical claim**

Describe the outputs as unit-impulse displacement responses rather than
absolute ground motion from a magnitude-calibrated earthquake source. Retain
the 4 s sampled-peak timing limitation.

- [ ] **Step 5: Verify the manuscript**

Run a case-insensitive scan for stale velocity, PGV, TPGV, `mm/s`, and `m/s`
terminology in active manuscript text. Then force a full LaTeX rebuild with
`latexmk -g -pdf -interaction=nonstopmode -halt-on-error main.tex` and verify
that the log contains no undefined citations/references, overfull boxes, or
LaTeX errors.
