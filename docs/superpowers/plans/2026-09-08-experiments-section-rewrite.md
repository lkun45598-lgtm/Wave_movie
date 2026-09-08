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

- [ ] **Step 1: Add original-method bibliography entries**

Add entries for cubic-convolution interpolation, EDSR, SwinIR, MWCNN, HAT,
and DRCT to `main.bib`. Preserve the existing citation-key capitalization
scheme and include DOI or official proceedings URL where available.

- [ ] **Step 2: Rewrite the baseline paragraph by model family**

State that Bicubic is the non-learned interpolation reference; U-Net is the
convolutional encoder--decoder; FNO is the operator-learning reference; EDM is
the pixel-domain diffusion reference; EDSR is a residual CNN; MWCNN is a
wavelet CNN; and SwinIR-, HAT-, and DRCT-style models represent transformer SR.
Use “task-adapted” or “style” for the compact repository implementations and
do not imply that official pretrained architectures were used unchanged.

- [ ] **Step 3: State the comparison controls precisely**

Document the common event split, three-component input/output, 400-epoch
budget for learned deterministic baselines, decoded physical-space scoring,
and model-specific batch sizes. Do not claim identical parameter counts,
optimizers, conditioning inputs, or implementations when the configurations
do not support that statement.

### Task 2: Insert the completed wavelet-centred ablation

**Files:**
- Modify: `JGR_Diffusion_model/tables/ablation_results.tex`
- Modify: `JGR_Diffusion_model/sections/4_experiments.tex`

- [ ] **Step 1: Replace the design-only table with numerical results**

Use one Wavelet-ResShift reference row followed by `Spatial ResShift`, `No
auxiliary maps`, `No source geometry`, `No structure losses`, `Uniform
wavelet objective`, and `No physical reconstruction loss`. Report RMSE,
SSIM, CSI, HIMSE, spectral error, PGV correlation, and sampled TPGV MAE. Copy
the Wavelet-ResShift row exactly from the baseline tables, including
`PGV_r=0.9383`.

- [ ] **Step 2: Define the complete wavelet-formulation ablation**

Describe `Spatial ResShift` as removing Haar DWT/IWT, joint subband
reconstruction, wavelet-weighted MSE, and wavelet relative-L2 while retaining
the auxiliary maps, diffusion schedule, and physical-domain composite loss.
Label the comparison as a complete wavelet-formulation ablation rather than
an isolated Haar-only test.

- [ ] **Step 3: Write quantitative attribution text**

Explain that removing the complete wavelet formulation, all conditioning, or
the physical-domain composite term causes the largest deterioration in RMSE
and HIMSE; source geometry has a stronger effect on eventwise PGV-related
diagnostics; the wavelet weighting/relative-L2 objective gives a moderate
gain; and the phase/coherence/polarization regularizers give the smallest but
consistent gain. Avoid percentage calculations that combine incompatible
PGV evaluation records.

- [ ] **Step 4: Remove obsolete ablation prose**

Delete references to unfinished runs, the design-only table, joint-mixer
checkpoints, wavefront-attention reverse comparisons, and the temporal-input
experiment from the main experiments section.

### Task 3: Integrate efficiency with the wavelet ablation

**Files:**
- Create: `JGR_Diffusion_model/tables/wavelet_efficiency.tex`
- Modify: `JGR_Diffusion_model/sections/4_experiments.tex`

- [ ] **Step 1: Add the paired efficiency table**

Report 410 epochs for both single-GPU runs, total training times of
13,337.87 s for spatial ResShift and 10,783.53 s for wavelet-domain ResShift,
mean epoch intervals of 31.95 s and 25.90 s, and epochs to normalized
validation RMSE 0.45 of 400 and 320, respectively.

- [ ] **Step 2: Interpret the result within its valid scope**

Report the 19.2% wall-clock reduction and 20% reduction in epochs required to
reach normalized validation RMSE 0.45. State that this is a system-level
comparison between paired spatial- and wavelet-domain ResShift
implementations; it is not an isolated causal estimate for Haar alone and is
not a comparison with the numerical solver runtime.

- [ ] **Step 3: Keep stochastic sampling outside the primary results**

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

- [ ] **Step 1: Scan for stale text and metric conflicts**

Run:

```bash
rg -n "will be inserted|temporal-input|joint mixers \(existing\)|0\\.91421|AUTHOR CHECK" JGR_Diffusion_model
```

Expected: no unfinished ablation text, no temporal experiment in the primary
results, no `0.91421`, and only simulation-metadata author checks that cannot
be resolved from the repository.

- [ ] **Step 2: Check all citation keys**

Extract citation keys from `4_experiments.tex` and confirm each occurs as an
entry in `main.bib`. Expected: no missing baseline citation keys.

- [ ] **Step 3: Compile the manuscript**

Run:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

from `JGR_Diffusion_model`. Expected: successful PDF generation with no
undefined citations or references. If `latexmk` is unavailable, run the
available LaTeX/BibTeX toolchain and report that limitation explicitly.

- [ ] **Step 4: Review the generated experiment pages**

Confirm that tables fit the page, arrows and units are correct, best values
are bolded consistently, and the baseline and ablation Wavelet-ResShift rows
match exactly.
