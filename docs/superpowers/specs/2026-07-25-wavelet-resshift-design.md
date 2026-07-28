# Frequency-Balanced Wavelet ResShift Design

## Objective

Improve the NZ wavefield ResShift baseline's wavefront geometry, correlation,
spectral energy, and physical amplitude recovery by moving residual-shifting
diffusion into an explicitly balanced Haar-wavelet domain. The implementation
must remain comparable with the existing three-component ResShift experiment
and expose controlled ablations suitable for a paper.

The first full candidate is `R3`: wavelet-domain ResShift, training-set
subband normalization, subband-weighted diffusion loss, and spatial-domain
structure and amplitude losses. The design is based on the image-domain and
feature-domain wavelet ideas in *Wavelet Diffusion Models are Fast and
Scalable Image Generators*, but adapts them to conditional wavefield
super-resolution and ResShift rather than reproducing its unconditional
DDGAN.

## Experimental Baseline

- Dataset: `/data/Wavefield-modeling/nz_wavefield_xyz_4x_full`.
- Mapping: joint `Vx`, `Vy`, and `Vz`, from `50 x 37` to `200 x 148`.
- Training patches: `16 x 16` LR to `64 x 64` HR.
- Normalization: the existing training-split PGN path.
- Diffusion: 15-step ResShift, `predict_type: xstart`, `kappa: 2.0`.
- Denoiser: the existing `UNetModelSwin` family.
- Current 500-sample physical-space ResShift means: PSNR `31.41 dB`,
  correlation `0.644`, and RMSE `1.058e-3`.
- Reference deterministic baseline: SwinIR has mean PSNR `34.07 dB`,
  correlation `0.804`, and RMSE `7.915e-4` on the same evaluation.

The existing ResShift configuration, trainer, checkpoints, and output
directories must remain unchanged.

## Transform Definition

Use one fixed, orthonormal, separable Haar transform. For every `2 x 2` block
with samples `a`, `b`, `c`, and `d`, compute four critically sampled bands:

```text
LL = ( a + b + c + d) / 2
LH = (-a - b + c + d) / 2
HL = (-a + b - c + d) / 2
HH = ( a - b - c + d) / 2
```

The inverse uses the transpose of the same orthonormal transform. DWT and IWT
must be differentiable PyTorch operations, preserve dtype and device, require
no external wavelet package, and satisfy both perfect reconstruction and
energy preservation within floating-point tolerance.

For three input components, concatenate bands in the following fixed order:

```text
LL_Vx, LL_Vy, LL_Vz,
LH_Vx, LH_Vy, LH_Vz,
HL_Vx, HL_Vy, HL_Vz,
HH_Vx, HH_Vy, HH_Vz
```

Thus an HR patch changes from `[B, 3, 64, 64]` to
`[B, 12, 32, 32]`. At full-field inference, the LR condition is bicubically
resized to the existing model-divisor-aligned output geometry before DWT. The
sample is reconstructed by IWT and cropped to `200 x 148` only after sampling.
Odd-sized tensors passed directly to DWT must fail with a clear error instead
of silently dropping a row or column.

## Wavelet Coordinate System

The dataset continues to produce PGN-normalized LR and HR fields. The trainer
bicubically upsamples LR to the aligned HR shape, then applies DWT to both the
HR target and the upsampled degraded condition:

```text
normalized HR -------------------------- DWT -> target coefficients
normalized LR -> bicubic to HR geometry -> DWT -> degraded coefficients
```

Compute one scalar mean and standard deviation for each of the 12 target
coefficient channels using only the training split. Use a streaming
accumulator in float64, save the resulting statistics with the resolved run
configuration, and register them as non-trainable model buffers so a
checkpoint is self-contained.

The same target-derived mean and standard deviation must normalize both HR and
degraded coefficients:

\[
  \tilde z = (z - \mu_{train,HR}) / \max(\sigma_{train,HR}, \epsilon).
\]

Using separate LR statistics would place the endpoints of the ResShift path in
different coordinate systems and is prohibited. Validation and test samples
must never contribute to these statistics. The standard-deviation floor is
`1e-6` and must be logged along with any channel that reaches it.

## Residual-Shifting Diffusion

Let `W` denote DWT plus fixed training-set subband normalization. The clean
target and degraded condition are

\[
  \tilde z_0 = W(x_0), \qquad \tilde z_y = W(y).
\]

Run the existing forward ResShift process directly in this coordinate system:

\[
q(\tilde z_t \mid \tilde z_0, \tilde z_y)
= \mathcal N\left(
\tilde z_0 + \eta_t(\tilde z_y-\tilde z_0),
\kappa^2\eta_t I
\right).
\]

This preserves the residual-shifting mean structure because Haar DWT is
linear. Band normalization makes a shared noise schedule meaningful for
low-energy high-frequency coefficients. Keep the existing 15-step schedule,
`kappa`, and `xstart` prediction in the first experiment; changing them at the
same time would confound the wavelet ablation.

The denoiser receives a 12-channel noisy wavelet state and a 12-channel
wavelet condition, and predicts 12 clean standardized coefficients. Its
wavelet-domain settings are:

- `image_size: 32` and `lq_size: 32`;
- `in_channels: 12`, `out_channels: 12`, and `lq_channels: 12`;
- the existing model width, channel multipliers, Swin depth, and attention
  width are retained initially;
- Swin window clamping at the smallest feature resolution follows the existing
  implementation.

Sampling starts from the standardized degraded coefficients plus ResShift
prior noise. The sampled coefficients are de-standardized and reconstructed by
IWT before any output crop, physical decode, metric, or visualization.

## Losses

Replace the scalar unweighted `xstart` diffusion MSE with a normalized
band-weighted MSE. Let the four band weights be

```text
LL = 1.00, LH = 1.50, HL = 1.50, HH = 1.25.
```

For band `b`, containing all three physical components, define

\[
L_{diff} =
\frac{\sum_b w_b\,\operatorname{mean}
[(\hat{\tilde z}_{0,b}-\tilde z_{0,b})^2]}
{\sum_b w_b}.
\]

`HH` is not assigned the largest weight because it is the band most exposed to
LR aliasing and diagonal noise. The loss implementation is restricted to the
configured `xstart` prediction mode and must reject incompatible prediction
types explicitly.

Reconstruct `pred_pixel = IWT(pred_coeff)` before computing auxiliary losses
against the PGN-normalized HR target. Use

\[
L_{total} = L_{diff} + 0.2\left(
L_1 + 0.05L_{grad} + 0.05L_{FFT-HF} + 0.05L_{amp}
\right).
\]

The first three spatial losses reuse the repository implementation. Define the
amplitude term per sample and physical component as

\[
L_{amp} = \operatorname{mean}_{n,c}
\frac{|\operatorname{std}_{h,w}(\hat x_{n,c})-
\operatorname{std}_{h,w}(x_{n,c})|}
{\operatorname{std}_{h,w}(x_{n,c})+10^{-6}}.
\]

This term is computed in normalized space during training. All reported
amplitude metrics remain decoded physical-space measurements. Correlation is
an evaluation metric, not a training loss in the first candidate, because
patchwise correlation becomes unstable on near-zero wavefield patches.

## Software Boundaries

Implement the feature through isolated components:

1. A fixed `HaarDWT2D`/`HaarIWT2D` module owns coefficient ordering, shape
   checks, and reconstruction.
2. A wavelet ResShift model class subclasses or wraps `UNetModelSwin`, owns the
   12 training statistics as registered buffers, and keeps the forward
   interface expected by the existing diffusion code.
3. A `WaveletResshiftTrainer` reuses ResShift scheduling and sampling while
   owning pixel-to-wavelet preparation, weighted diffusion loss, inverse
   reconstruction, and auxiliary losses.
4. A training-only statistics utility computes the 12 target statistics and
   writes a machine-readable artifact before DDP launch.
5. A new configuration and launcher select `WaveletResshift` and write to a
   timestamped output directory.

Do not modify the behavior selected by `model.name: Resshift`. Shared code may
only receive backward-compatible helpers. Do not introduce `pywt` or another
runtime dependency for a four-filter fixed transform.

## Training and Selection

Use staged validation before committing four GPUs to a full run:

1. CPU transform and model-shape tests.
2. A small deterministic overfit test verifies that loss decreases and IWT
   output is finite.
3. A short single-GPU training smoke test exercises checkpoint save/load and
   inference.
4. A four-rank DDP smoke test verifies synchronized startup and gradients.
5. A 300-epoch four-GPU run uses the same data split, batch semantics,
   optimizer, learning rate, scheduler, seed, and evaluation cadence as the
   existing ResShift baseline unless 12-channel memory use requires a smaller
   per-rank batch. Any batch change must preserve or report effective global
   batch and optimizer updates.

The initial full run uses the confirmed `R3` settings. Do not automatically
change band weights during a run. If pilot visualization shows ringing or
high-frequency energy inflation, create a separately named configuration with
reduced high-band weights so every experiment remains reproducible.

## Paper Ablations

All switches live in the same implementation so the following variants differ
only by configuration:

- `R0`: existing pixel-domain ResShift.
- `R1`: wavelet-domain ResShift without target subband standardization or band
  weighting.
- `R2`: wavelet domain plus target-derived subband standardization, all band
  weights equal to one.
- `R3`: `R2` plus the specified high-band weighting and amplitude auxiliary
  loss.
- `R4` (deferred): `R3` plus DWT/IWT-based internal U-Net up/downsampling and
  frequency residual blocks.

`R4` is outside the first implementation. It is considered only after `R2` or
`R3` demonstrates that the wavelet coordinate system improves the target
metrics. This keeps the contribution attributable and avoids reproducing the
natural-image paper's full generator before validating its relevance to
wavefields.

## Evaluation

Evaluate at least the same 500 physical-space test samples used by the current
comparison. Report per-component and aggregate:

- PSNR and RMSE;
- Pearson correlation;
- prediction-to-HR standard-deviation ratio;
- radial spectral energy error, split into low, middle, and high wavenumbers;
- inference time and peak GPU memory.

Use the established seismic field palette for multi-frame visualization. For
the same station and frame IDs, show bicubic LR, Wavelet ResShift, HR, and
absolute error, plus radial spectra. Inspect early and late frames separately
so averages cannot hide amplitude collapse.

The engineering run is valid only when checkpoint reload reproduces inference,
all metrics are finite, and output shapes and crop locations match HR exactly.
The scientific candidate advances when it beats the current ResShift aggregate
correlation and RMSE, reduces aggregate `abs(std_ratio - 1)`, and does not
reduce any component's correlation by more than `0.01`. Closing the gap to
SwinIR is a research target, not a claimed outcome.

## Required Tests

- DWT/IWT exact reconstruction for random tensors and all three components.
- Parseval energy preservation for the orthonormal transform.
- Expected coefficient ordering on a hand-computed `2 x 2` tensor.
- Rejection of odd spatial dimensions.
- Statistics use only the train split and apply one shared coordinate system
  to target and degraded coefficients.
- Model forward shape `[B, 12, 32, 32]` and finite gradients.
- Weighted diffusion loss equals ordinary MSE when all weights are one.
- Increasing a single band's synthetic error changes the loss according to
  that band's configured weight.
- Training and inference both reconstruct pixel-domain tensors before spatial
  losses, crop, and evaluation.
- Checkpoint round trip includes wavelet means and standard deviations.
- Existing pixel-domain ResShift regression tests continue to pass.

## Failure Handling and Reproducibility

- Abort before full training on non-finite statistics, a failed reconstruction
  test, loss divergence, missing coefficient buffers, or output misalignment.
- Preserve the resolved configuration, statistics artifact, logs, checkpoint,
  GPU mapping, dependency versions, and git revision in the output directory.
- Never reuse statistics from a different dataset, split, frame limit,
  component order, or normalization policy.
- A failed wavelet experiment must not overwrite current ResShift or FNO
  artifacts.

## Change Boundary

The first implementation may add the wavelet transform module, wavelet model
wrapper, wavelet trainer, statistics utility, tests, configuration, launcher,
and evaluation integration. It may make only backward-compatible registration
or helper changes to shared modules. Internal wavelet U-Net blocks, temporal
conditioning, alternative wavelet families, learnable filters, adversarial
losses, and diffusion-schedule tuning are explicitly deferred.
