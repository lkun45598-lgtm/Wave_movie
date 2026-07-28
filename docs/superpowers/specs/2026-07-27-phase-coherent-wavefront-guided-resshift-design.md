# Phase-Coherent Wavefront-Guided Wavelet ResShift Design

## Status and Decision

This document defines the approved `B` direction for the next NZ wavefield
ResShift experiment. The method is named **Phase-Coherent Wavefront-Guided
Wavelet ResShift** (`PCWG-ResShift`) and will be tracked as Wavelet-ResShift
`V4`.

V4 evolves the completed Wavelet-ResShift V3 instead of replacing it. It keeps
the stable, critically sampled Haar coefficient diffusion state and adds only
three targeted capabilities:

1. explicit joint mixing among `LL/LH/HL/HH` and `Vx/Vy/Vz`;
2. wavefront-guided overlapping attention for local structural continuity;
3. local complex-wavelet phase, wavefront-coherence, and three-component
   polarization supervision.

The design does not use a temporal input sequence, does not predict a middle
frame, and does not claim an incomplete 2D derivative to be a full 3D physical
conservation law.

## Objective

Improve the exact position, thickness, phase, and connectivity of reconstructed
wavefronts while preserving the high-frequency gains already obtained by V3.
The method must improve scientific reconstruction fidelity, not merely produce
visually plausible high-frequency energy.

The current full-test reference set contains 23 held-out events and 75 frames
per event, for 1,725 samples. Its aggregate physical-space results are:

| Model | PSNR | Corr | RMSE | Spectral high error |
|---|---:|---:|---:|---:|
| SwinIR | 34.9396 | 0.8563 | 5.554e-4 | 0.7886 |
| Wavelet-ResShift V3 | 33.9448 | 0.8263 | 6.174e-4 | 0.7316 |
| Original ResShift | 32.7476 | 0.7772 | 7.236e-4 | 0.7892 |

V3 already has better high-frequency spectral error than SwinIR. Therefore,
V4 must not be justified by "more high frequency." Its target is to convert
that energy into correctly located and connected wavefront structure and to
close the V3-to-SwinIR low/mid-frequency and correlation gaps.

## Locked Experimental Protocol

The following protocol is immutable across the V4 ablations:

- dataset: `/data1/user/lz/wave_movie_new/outputs/datasets/`
  `nz_wavefield_xyz_4x_eventsplit_aligned_offset2_f5to79_seed42`, the
  event-split, aligned NZ three-component dataset used by the final V3 and fair
  baselines;
- split unit: complete seismic events, never frame-level random splitting;
- usable target frames: `5..79`, inclusive;
- pairing: one `LR(t-2)` frame predicts one `HR(t)` frame;
- model input/output: single frame in, single frame out;
- physical variables: joint `Vx`, `Vy`, and `Vz`;
- scale: `4x`, from `50 x 37` to `200 x 148`;
- training crop: `16 x 16` LR to `64 x 64` HR;
- normalization: the established PGN data normalization;
- full-test reporting: all 1,725 samples, with per-event and per-frame records;
- full-field inference: existing 50% overlapping patch reconstruction with
  Hann blending;
- random seed and event split: identical to V3 unless an experiment is
  explicitly labeled as a repeated-seed robustness run.

No result from a changed frame range, temporal window, pairing offset, or
frame-level split can be placed in the main V4 ablation table.

## Diagnosis Addressed by the Design

### Fidelity versus generative freedom

The original ResShift configuration uses the perceptually oriented schedule
power `p=0.3` with 15 diffusion steps. The ResShift paper shows that increasing
`p` improves reference fidelity while reducing hallucinated perceptual detail,
and that fewer sampling steps can also improve PSNR. Scientific wavefield
reconstruction values phase and position fidelity over natural-image realism.

V4 therefore includes a schedule calibration gate before the architecture
ablation. This is a baseline calibration, not a claimed architectural
contribution.

### Frequency weighting versus phase correctness

V3 standardizes each of its 12 coefficient channels and then applies band
weights `[1.0, 1.5, 1.5, 1.35]`. For a physical coefficient error, the
standardized weighted loss has effective sensitivity `w_b / sigma_b^2`. With
the current training statistics, the HH-to-LL sensitivity is approximately
`169x`, `177x`, and `155x` for `Vx`, `Vy`, and `Vz`, respectively.

Whitening is retained because it improves diffusion conditioning. The extra
fixed high-band emphasis is removed from the V4 default because the empirical
result already shows better high-frequency energy but worse low/mid-frequency
fidelity. Equal weights in standardized space are the V4 default; the old
weights remain an ablation.

### Representation and connectivity

Real separable Haar is critically sampled, shift-variant, and limited to three
detail directions. This is especially problematic when the wavefront truly
moves between `t-2` and `t`. Replacing the entire diffusion state by a redundant
dual-tree transform would substantially increase memory and destabilize the
existing checkpoint. V4 instead uses a complex directional transform only for
training supervision while retaining Haar for the diffusion state.

V3's band-specific input adapters and output heads share a common U-Net trunk,
so the bands are not fully independent. However, V3 has no explicit residual
operator that enforces joint cross-band refinement at its input and output, and
its window attention does not use wavefront direction or overlapping K/V
windows. V4 adds these capabilities explicitly.

## Architecture

### Overall data flow

```text
LR(t-2), conditions
        |
        +-- bicubic to HR grid -- Haar DWT -- standardize -- degraded state
        |                                      |
        |                                      +-- JointWaveletBandMixer
        |
        +-- vector magnitude -- structure tensor -- (nx, ny, coherence)
                                                       |
noisy Haar state -- JointWaveletBandMixer -- shared Wavelet-ResShift U-Net
                                                       |
                                  Wavefront-Guided Overlapping Attention
                                                       |
                                  joint output refinement -- 12 coefficients
                                                       |
                              de-standardize -- Haar IWT -- predicted Vx/Vy/Vz
                                                       |
                              pixel + DTCWT phase + coherence + polarization loss
```

The existing six coordinate/source conditions remain present:
`x`, `y`, `t`, `source_dx`, `source_dy`, and `source_r`. The three geometry maps
are derived internally from the 12 physical LR coefficient channels and guide
attention directly; they are not appended to the public LQ tensor and do not
replace those six maps.

### JointWaveletBandMixer

`JointWaveletBandMixer` receives a tensor in the established band-major order:

```text
LL_Vx, LL_Vy, LL_Vz,
LH_Vx, LH_Vy, LH_Vz,
HL_Vx, HL_Vy, HL_Vz,
HH_Vx, HH_Vy, HH_Vz
```

It applies a residual joint mapping over all 12 channels:

\[
  M(z) = z + W_2\,\operatorname{SiLU}
  \left(DW_{3\times3}\,W_1 z\right),
\]

where `W1` and `W2` are `1 x 1` channel projections and `DW` is a depthwise
`3 x 3` spatial convolution. `W2` is zero-initialized, so loading a V3
checkpoint initially reproduces V3 behavior exactly. The hidden width is 48
channels by default.

Separate instances are used for:

1. the noisy diffusion state after the existing band adapter;
2. the physical LR coefficient condition after its existing band adapter;
3. the concatenated 12-channel prediction after the band heads.

The mixers are not grouped by frequency or component. Every output channel can
depend on every band and physical component. This is the explicit cross-band
and cross-component coupling missing from V3.

### WavefrontGeometryEncoder

Let the bicubically upsampled LR physical field be
`v=(Vx,Vy,Vz)`. Define its amplitude map:

\[
  A = \sqrt{V_x^2 + V_y^2 + V_z^2 + \epsilon^2}.
\]

Use fixed centered spatial differences followed by Gaussian smoothing to
construct the 2D structure tensor:

\[
J_\rho = G_\rho *
\begin{bmatrix}
A_x^2 & A_xA_y\\
A_xA_y & A_y^2
\end{bmatrix}.
\]

Let `lambda_1 >= lambda_2` be its eigenvalues. The eigenvector `n` associated
with `lambda_1` is the local wavefront normal, and the orthogonal vector is the
tangent `tau`. Define coherence:

\[
  c = \frac{\lambda_1-\lambda_2}
  {\lambda_1+\lambda_2+\epsilon}.
\]

Inside the V4 model, the first 12 standardized LQ channels are de-standardized
with the registered V3 wavelet statistics and reconstructed by Haar IWT. The
encoder returns `(n_x, n_y, c)` at the Haar coefficient resolution. The
attention bias is sign-invariant in `n`, so the eigenvector's `+/-` ambiguity
does not require arbitrary sign selection. Geometry is detached from gradient
flow: it describes the observed condition and is not a learnable target.

In quiet or isotropic regions where amplitude or coherence is below its
configured threshold, `c` is set to zero and the attention block falls back to
ordinary overlapping attention.

### Wavefront-Guided Overlapping Cross-Attention

Two attention blocks are inserted at the highest wavelet feature resolution:

1. one after the first high-resolution encoder stage;
2. one before the final high-resolution output stage.

The first uses an unshifted query partition and the second uses a half-window
shift. Query windows are `8 x 8`. Key/value regions are centered on the same
windows but expanded to `12 x 12`, corresponding to overlap ratio `0.5`.
Padding must preserve spatial shape.

For query position `i` and key position `j`, the attention logit is:

\[
  \ell_{ij} =
  \frac{q_i^\top k_j}{\sqrt d}
  + R_{ij}
  - \alpha c_i
  \frac{\left[n_i^\top(p_j-p_i)\right]^2}{\sigma_n^2},
\]

where `R` is a learned relative-position bias. The final term penalizes
neighbors that cross the estimated normal direction and therefore favors
connections along the same local wavefront. The bias strength `alpha` is
parameterized with `softplus`, initialized to `0.1`, and can approach zero when
the directional prior is unhelpful. The attention block's output projection,
not `alpha`, is zero-initialized. The complete block therefore contributes
exactly zero at initialization while `alpha` still receives a usable gradient
after the output branch begins learning.

The attention output is added through a zero-initialized residual projection.
No guided attention is added at `16 x 16`, `8 x 8`, or `4 x 4` in the first V4
candidate. This keeps the change focused on local wavefront breaks and limits
memory cost. Lower-resolution placement is a deferred ablation, not part of
the main method.

### Conditioning boundary

The public model condition remains exactly 18 channels:

- 12 standardized physical Haar coefficients;
- 6 established coordinate/source maps.

Only the 12 physical coefficient channels pass through the physical band
mixer. The six metadata maps keep the existing V3 auxiliary stem. Geometry is
derived internally and passed only to the two guided-attention blocks. Keeping
`lq_channels=18` preserves the V3 input-convolution and auxiliary-stem shapes,
which is required for exact checkpoint reuse.

## Diffusion and Schedule Calibration

V4 keeps `predict_type=xstart`, the residual-shifting forward process, and a
standardized Haar state. A validation-only calibration precedes the full V4
run:

| Candidate | Steps `T` | Power `p` | Kappa |
|---|---:|---:|---:|
| S0 | 15 | 0.3 | 1.5 |
| S1 | 15 | 1.0 | 1.5 |
| S2 | 15 | 2.0 | 1.5 |
| S3 | 10 | 1.0 | 1.5 |
| S4 | 10 | 2.0 | 1.5 |

Each candidate starts from the same best V3 checkpoint, uses V3 architecture,
equal standardized band weights, and the same validation events, and is
fine-tuned for exactly 30 epochs with the resolved V3 batch and sampler
semantics. Selection uses the validation-only score:

\[
S_{fid} = z(\mathrm{PSNR}) + z(\mathrm{Corr})
- z(\mathrm{RMSE}) - 0.5z(E_{low}) - 0.5z(E_{mid}),
\]

where each `z` is standardized across the five candidates. Test events do not
participate in schedule selection. The selected schedule is frozen before any
architecture/loss ablation. `kappa=1.5` is held constant at this gate to keep
the calibration bounded; a separate `kappa` study is optional after V4.

## Loss Design

### Base objective

The diffusion state remains standardized for numerical conditioning, but the
default standardized band weights become:

```text
LL = 1.0, LH = 1.0, HL = 1.0, HH = 1.0
```

The previous V3 weights are retained as a named ablation. The base objective is
the mean standardized `xstart` MSE plus band-relative L2 with its quiet-patch
floor. The band-relative L2 coefficient is reduced from `0.1` to `0.05` in the
first V4 candidate because phase and coherence now provide targeted detail
supervision.

After inverse Haar reconstruction, retain pixel L1 with weight `1.0`. Remove
the global per-component standard-deviation amplitude loss and the magnitude-
only high-frequency FFT loss from the V4 default. Their roles are replaced by
local complex-wavelet and vector-field losses. The old terms remain available
for ablation only.

### Amplitude-weighted complex-wavelet phase loss

Apply a fixed one-level 2D dual-tree complex wavelet transform (DTCWT) to the
predicted and target `Vx/Vy/Vz` fields during training. Use six oriented complex
detail bands. The DTCWT is an auxiliary analysis transform only; it is not the
diffusion state and adds no inference-time computation.

For target coefficient `C*=a* exp(i phi*)` and predicted coefficient
`Chat=ahat exp(i phihat)`, calculate phase disagreement without explicitly
calling `atan2`:

\[
d_\phi = 1 -
\frac{
\Re(\hat C)\Re(C^*) + \Im(\hat C)\Im(C^*)
}{
|\hat C|\,|C^*|+\epsilon
}.
\]

Define the target-derived weight:

\[
w = m\,\operatorname{clip}
\left(\frac{a^*}{\operatorname{mean}(a^*)+\epsilon},0,5\right),
\]

where `m` excludes coefficients below 10% of the per-sample,
per-component, per-orientation target maximum. The phase loss is:

\[
L_{phase} = \frac{\sum w d_\phi}{\sum w+\epsilon}.
\]

The zero-active-coefficient case returns exactly zero. Gradients flow only
through predicted coefficients. The reference implementation uses
`pytorch-wavelets==1.3.0` with `DTCWTForward(J=1, biort="near_sym_a",
qshift="qshift_a", mode="symmetric")`. It must fail clearly if that training
dependency is unavailable and must never silently replace DTCWT phase with
real Haar coefficients. The transform is applied to the PGN-normalized
predicted and target pixel fields before physical-unit decoding.

### Wavefront-coherence loss

Build a second structure tensor from the target amplitude map during loss
calculation. Unlike attention geometry, this target geometry is used only as a
supervised training weight. Let `e = Ahat - A*` be the vector-magnitude error.
Using target normal `n*`, tangent `tau*`, and coherence `c*`, define:

\[
L_{coh} =
\frac{\sum m_Ac^*
\left(
|\tau^{*\top}\nabla e|
+ 0.5|n^{*\top}\nabla e|
\right)}
{\sum m_Ac^*+\epsilon}.
\]

`m_A` is active where target amplitude is at least 10% of the per-sample
target maximum. Tangential error receives the larger weight because its main
role is to suppress wavefront breaks; normal displacement is already directly
penalized by the phase loss. This is a structure prior, not a claim that the
field obeys a new PDE.

### Three-component polarization loss

For `v=(Vx,Vy,Vz)`, use an active target-amplitude mask and define:

\[
L_{pol} =
\mathbb E_{m_A}
\left[
1-
\frac{\hat v\cdot v^*}
{\|\hat v\|_2\|v^*\|_2+\epsilon}
\right].
\]

The signed cosine is intentional: replacing it by an absolute cosine would
consider an opposite velocity vector correct. Quiet pixels are excluded. This
loss enforces joint component orientation without asserting a full elastic
wave equation for which the repository does not contain all required spatial
and temporal derivatives.

### Total objective and warmup

The first full V4 candidate uses:

\[
L_{total} = L_{diff} + L_{pixel}
+ 0.002L_{phase}
+ 0.003L_{coh}
+ 0.001L_{pol}.
\]

All three new losses are zero for the first five fine-tuning epochs and then
linearly warm up to their full coefficients over the next 15 epochs. These
small coefficients follow the staged-detail-loss behavior observed in WRD and
prevent a bounded `O(1)` phase term from dominating the late-stage V3 losses,
which are approximately `O(1e-3)`.

If a new term contributes more than 20% of the scalar total loss or more than
30% of the pre-clipping gradient norm for three consecutive epochs, the run is
marked invalid for main-table comparison and restarted with that term's weight
halved under a new, recorded configuration. Weights are never changed silently
inside a running experiment. Scalar contribution is measured as
`abs(lambda_k * L_k) / sum_j abs(lambda_j * L_j)`, and gradient contribution is
`norm(grad(lambda_k * L_k)) / norm(grad(L_total))` on the logged diagnostic
batches.

## Training Strategy

### Checkpoint initialization

Initialize from the best final V3 checkpoint at
`outputs/nz_wavefield_wavelet_resshift_xyz_4x_v3_offset2_f5to79_`
`20260727_040452/best_model.pth`. All new residual output projections start at
zero; the internal directional strength uses the `0.1` initialization defined
above. Loading uses an explicit compatibility report:

- existing V3 keys must load exactly;
- only the documented V4 mixer, geometry, attention, and output-refiner keys
  may be missing;
- unexpected missing or shape-mismatched V3 keys are fatal;
- saved V4 checkpoints include a method-version tag and the selected schedule.

This makes the first V4 forward pass equivalent to V3 apart from the separately
approved equal-band loss and selected diffusion schedule.

### Pilot stages

1. **Schedule gate:** run `S0..S4` on validation events with V3 architecture,
   equal band weights, and identical optimizer updates.
2. **Cross-band stage:** load V3, enable the three zero-initialized joint
   mixers, and fine-tune for 30 epochs with only base losses.
3. **Attention stage:** enable the two zero-initialized guided overlapping
   attention blocks and fine-tune for 30 epochs with only base losses.
4. **Structure stage:** activate phase, coherence, and polarization losses with
   the specified 5-epoch delay and 15-epoch warmup; continue for 100 epochs.

Stages 2-4 form one 160-epoch pilot trajectory and are individually
checkpointed for stability inspection. Those intermediate checkpoints are not
the formal ablation results because later checkpoints have received more
optimizer updates.

### Equal-budget paper runs

Every formal schedule/architecture/loss control starts independently from the
same best V3 checkpoint and receives exactly 160 fine-tuning epochs under the
resolved V3 batch, sampler, and optimizer-step semantics. If an OOM-driven
batch change is required, gradient accumulation preserves the measured V3
number of optimizer updates per epoch. The full A8 method follows the same
progressive activation schedule as pilot stages 2-4; smaller ablations keep
their enabled modules active over the corresponding intervals and otherwise
continue base-loss training so all runs receive the same total updates.

No test metric is used for early stopping, schedule selection, loss-weight
selection, or checkpoint selection. Total pretraining plus fine-tuning compute
is reported for V4 rather than presenting it as a from-scratch 160-epoch model.

## Software Boundaries

Implementation must keep responsibilities isolated:

1. `JointWaveletBandMixer` owns only 12-channel joint residual refinement.
2. `WavefrontGeometryEncoder` owns coefficient de-standardization, Haar IWT,
   amplitude, finite differences, structure-tensor eigen-analysis, thresholds,
   and geometry-map resizing inside the V4 model.
3. `WavefrontGuidedOverlapAttention` owns window extraction, overlap,
   relative-position bias, geometry bias, shape restoration, and padding.
4. Phase/coherence/polarization loss functions are independent of the trainer
   and return scalar losses plus diagnostic counts.
5. `UNetModelSwinWaveletV4` composes the new modules without changing the
   behavior selected by the V3 model class.
6. `WaveletResshiftV4Trainer` owns condition construction, loss warmup, and
   per-term logging while reusing existing diffusion and full-image inference.
7. A new V4 config and launcher write to a new timestamped output directory;
   V3 configs, checkpoints, and results are immutable.
8. A V4 evaluation utility adds phase and wavefront metrics while preserving
   the established physical-space evaluator.

No general refactor of the ResShift framework, dataset loader, or unrelated
baselines is in scope.

## Numerical and Failure Handling

- Structure-tensor eigenvectors and eigenvalues use `torch.linalg.eigh` on the
  symmetric `2 x 2` tensor in float32 with `epsilon=1e-6`.
- Geometry values must be finite and satisfy `0 <= coherence <= 1` before
  entering attention.
- Quiet/isotropic regions produce zero geometry bias, never NaN directions.
- DTCWT phase division uses a magnitude floor and returns zero on an empty
  active mask.
- Attention padding is removed exactly and output shape must equal input shape.
- The learned directional strength is non-negative and logged per attention
  block.
- A nonfinite loss identifies the offending term and aborts the run; it cannot
  be replaced by zero silently.
- If attention causes OOM, first reduce V4 attention embedding/head width, then
  per-rank batch size with gradient accumulation. Do not change the 64-pixel
  HR crop, data split, or frame protocol to conceal memory pressure.
- Existing gradient clipping remains enabled. Per-term pre-clipping gradient
  norms are logged during the warmup window.

## Evaluation and New Structure Metrics

Continue reporting PSNR, correlation, RMSE, standard-deviation ratio, and
low/mid/high radial spectral errors for every component and in aggregate.
Add the following target-referenced metrics on the same 1,725 samples.

### Active DTCWT phase error

Report the weighted mean angular error in radians over the same active DTCWT
coefficients used by `L_phase`:

\[
E_{phase} = \frac{\sum w\,|\operatorname{wrap}(\hat\phi-\phi^*)|}
{\sum w+\epsilon}.
\]

Report aggregate and per-orientation values.

### Coherence-weighted gradient-orientation error

On active coherent target pixels, calculate:

\[
E_{orient} =
\frac{\sum m_Ac^*\,
\arccos\left(
\frac{|\nabla\hat A\cdot\nabla A^*|}
{\|\nabla\hat A\|\|\nabla A^*\|+\epsilon}
\right)}
{\sum m_Ac^*+\epsilon}.
\]

The absolute dot product removes normal-sign ambiguity. Values are reported in
degrees.

### Wavefront ridge displacement

Define target and prediction ridge pixels as non-maximum amplitude points
along the target local normal, restricted to pixels above the 75th amplitude
percentile of the active target region. Report the symmetric Chamfer distance
between prediction and target ridge sets in HR pixels. The same target-derived
threshold and normal field are used for all models.

### Wavefront fragmentation

Skeletonize the ridge masks and report the number of connected components per
1,000 ridge pixels. This is an evaluation-only topology metric. It is never a
training loss and uses one fixed connectivity convention for all methods.

All structure metrics must report valid-sample counts. Empty-wavefront samples
are excluded from the metric denominator and counted separately rather than
being assigned an artificial perfect score.

Before any V4 result is interpreted, run the new structure evaluator once on
the archived V3 and SwinIR full-test predictions. These frozen baseline values
define the phase, orientation, ridge-displacement, and fragmentation references
used in acceptance tests; they are never recomputed with model-specific
thresholds.

## Mathematical Analyses for the Paper

### Transform shift sensitivity

For transform `W` and one-pixel translation `T_delta`, measure:

\[
S_W(\delta)=
\mathbb E_x
\frac{\|W(T_\delta x)-\widetilde T_\delta W(x)\|_2}
{\|W(x)\|_2+\epsilon},
\]

where `Ttilde` is the corresponding coefficient-grid shift. Compare Haar,
`bior1.3`, and DTCWT analysis on training and held-out events. This analysis
supports the use of DTCWT phase supervision without requiring DTCWT as the
diffusion state.

### Coefficient conditioning

Estimate the covariance condition number of unstandardized and standardized
Haar coefficient vectors on the training split. Report eigenvalue spectra and
condition numbers using a fixed random sample budget. This separates the
numerical benefit of whitening from the reconstruction effect of extra band
weighting.

### Cross-band dependency

Report the normalized off-diagonal covariance energy among the four physical
bands before and after the joint mixers. The statistic is descriptive, not a
training target. It tests the claim that V4 learns nontrivial cross-band
coupling rather than merely adding parameters.

## Ablation Matrix

All newly trained controls use the locked event split, frames, pairing, seed,
and 160-epoch fine-tuning budget. `R0` is the archived V3 reference and is not
retrained. `A0` is an equal-compute control that retains the original V3
schedule and weights. `A1..A8` use the validation-selected schedule.

| ID | Selected schedule | Equal band weights | Joint mixers | Overlap attention | Direction bias | Phase | Coherence | Polarization |
|---|---|---|---|---|---|---|---|---|
| R0 | no | no | no | no | no | no | no | no |
| A0 | no | no | no | no | no | no | no | no |
| A1 | yes | no | no | no | no | no | no | no |
| A2 | yes | yes | no | no | no | no | no | no |
| A3 | yes | yes | yes | no | no | no | no | no |
| A4 | yes | yes | yes | yes | no | no | no | no |
| A5 | yes | yes | yes | yes | yes | no | no | no |
| A6 | yes | yes | yes | yes | yes | yes | no | no |
| A7 | yes | yes | yes | yes | yes | yes | yes | no |
| A8 | yes | yes | yes | yes | yes | yes | yes | yes |

`R0` is the exact final V3 reference. `R0` versus `A0` measures additional
fine-tuning under the unchanged V3 method. `A0` versus `A1` isolates the
selected schedule at equal compute, and `A1` versus `A2` isolates equal
standardized band weighting. `A4` versus `A5` isolates the structure-tensor
bias from the cost of overlapping attention. `A6..A8` isolate the mathematical
losses. Parameter count, peak memory, training time, and inference time
accompany the accuracy metrics.

At minimum, the main paper reports `R0`, `A0`, `A1`, `A2`, `A3`, `A4`, `A5`,
`A6`, and `A8`. `A7` may move to supplementary material if table space is
limited, but its result must still be produced before claiming the
polarization term's independent value.

## Acceptance Criteria

V4 is promoted as the paper's main ResShift method only if the locked full
test evaluation satisfies all of the following:

1. aggregate PSNR is greater than `33.9448`;
2. aggregate correlation is greater than `0.8263`;
3. aggregate RMSE is less than `6.174e-4`;
4. active phase error improves by at least 5% relative to V3;
5. at least one of ridge displacement or fragmentation improves by at least
   5%, and neither worsens by more than 2%;
6. gains are not confined to one event: at least 60% of test events improve in
   correlation or PSNR;
7. no component (`Vx`, `Vy`, or `Vz`) has more than a 1% RMSE regression;
8. inference remains finite and deterministic under a fixed sampling seed,
   and no new seam artifact is introduced by full-field patch reconstruction;
9. compared with the equal-compute unchanged-method control `A0`, full method
   `A8` improves at least two of PSNR, correlation, and RMSE and does not
   regress the third by more than 0.1%.

Matching or exceeding SwinIR's `34.9396` PSNR and `0.8563` correlation is the
stretch target, not the minimum validity threshold. If V4 improves only
high-frequency spectral error without meeting the phase and structure gates,
the method is rejected as another energy-only improvement.

Statistical reporting uses paired event/frame samples and event-level
bootstrap 95% confidence intervals. Hyperparameters are selected on validation
events only; the full test set is evaluated after the configuration is frozen.

## Paper Claim Boundary

The defensible method claim is:

> PCWG-ResShift couples standardized Haar residual-shifting diffusion with
> joint cross-band refinement, local wavefront-guided overlapping attention,
> and amplitude-aware complex phase and vector-polarization supervision for
> single-frame three-component seismic wavefield super-resolution.

The following claims are prohibited without additional data and derivation:

- full elastic-wave-equation satisfaction;
- exact P/S-wave separation;
- conservation of 3D divergence or curl from a 2D spatial snapshot;
- temporal consistency learned from multiple input frames;
- universal superiority of Haar, `bior1.3`, or DTCWT outside the measured
  dataset and ablation.

## References Informing the Design

- Yue et al., *ResShift: Efficient Diffusion Model for Image Super-resolution
  by Residual Shifting*, NeurIPS 2023, arXiv:2307.12348.
- Liu et al., *Multi-Level Wavelet-CNN for Image Restoration*, CVPRW 2018,
  arXiv:1805.07071.
- Phung et al., *Wavelet Diffusion Models are Fast and Scalable Image
  Generators*, CVPR 2023.
- Yi et al., *Efficient Kilometer-Scale Precipitation Downscaling with
  Conditional Wavelet Diffusion*, JGR: Machine Learning and Computation, 2026,
  DOI:10.1029/2025JH000941.
- Yao et al., *Wave-ViT: Unifying Wavelet and Transformers for Visual
  Representation Learning*, ECCV 2022, arXiv:2207.04978.
- Chen et al., *Activating More Pixels in Image Super-Resolution Transformer*,
  CVPR 2023, arXiv:2205.04437.
- Jiang et al., *Focal Frequency Loss for Image Reconstruction and Synthesis*,
  ICCV 2021, arXiv:2012.12821.
- Selesnick, Baraniuk, and Kingsbury, *The Dual-Tree Complex Wavelet
  Transform*, IEEE Signal Processing Magazine, 2005,
  DOI:10.1109/MSP.2005.1550194.
- Chaux, Duval, and Pesquet, *Image Analysis Using a Dual-Tree M-Band Wavelet
  Transform*, IEEE TIP 2006, arXiv:1702.08534.
- Fomel and Liu, *Seislet Transform and Seislet Frame*, Geophysics 2010,
  DOI:10.1190/1.3380591.
- Brandolin et al., *PINNslope: Seismic Data Interpolation and Local Slope
  Estimation with Physics-Informed Neural Networks*, arXiv:2305.15990.
- Guth et al., *Wavelet Score-Based Generative Modeling*, arXiv:2208.05003.
