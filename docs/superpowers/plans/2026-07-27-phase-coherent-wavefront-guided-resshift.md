# Phase-Coherent Wavefront-Guided Wavelet ResShift Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an isolated Wavelet-ResShift V4 that improves single-frame three-component wavefront phase and connectivity through joint band mixing, structure-tensor-guided overlapping attention, and phase/coherence/polarization losses.

**Architecture:** Extend the existing V3 model and trainer under new class names. Preserve the 12-channel standardized Haar diffusion state, 18-channel public LQ condition, V3 dataset protocol, and V3 checkpoint keys; derive geometry internally from de-standardized LR coefficients. New residual branches are zero-initialized, and all new scientific losses operate on reconstructed PGN-normalized pixel fields.

**Tech Stack:** Python 3, PyTorch, pytest, PyYAML, `pytorch-wavelets==1.3.0` for the training-only DTCWT phase loss, NumPy/SciPy/scikit-image for evaluation.

---

## File Map

Create these focused modules:

- `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/models/resshift/models/wavefront_v4.py`: joint band mixer, wavefront geometry encoder, overlapping guided attention, and V3-compatible V4 U-Net wrapper.
- `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/trainers/wavefront_losses.py`: DTCWT phase, coherence, and polarization losses plus warmup helper.
- `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/trainers/wavelet_resshift_v4.py`: V4 trainer configuration, V3 weight initialization, geometry-aware loss logging, and training loop.
- `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/tests/test_wavefront_v4.py`: focused CPU model-component and checkpoint-compatibility tests.
- `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/tests/test_wavefront_losses.py`: focused CPU loss tests, including quiet masks and finite gradients.
- `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/requirements-pcwg.txt`: pinned training-only DTCWT dependency.
- `tools/wavefront_structure_metrics.py`: reusable NumPy structure metrics.
- `tools/analyze_pcwg_representation.py`: shift-sensitivity, covariance
  conditioning, and cross-band-dependency analyses.
- `tools/generate_pcwg_schedule_configs.py`: deterministic S0-S4 validation
  schedule configs.
- `tests/test_wavefront_structure_metrics.py`: evaluator metric tests.
- `configs/nz_wavefield_wavelet_resshift_xyz_4x_v4.yaml`: frozen first full V4 configuration.
- `run_nz_wavelet_resshift_xyz_4gpu_v4.sh`: isolated four-GPU launcher.
- `run_nz_pcwg_schedule_gate.sh`: equal-update validation-only S0-S4 launcher.

Modify only these integration files:

- `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/trainers/__init__.py`: register `WaveletResshiftV4`.
- `tools/evaluate_nz_wavelet_resshift.py`: optionally compute and summarize the new structure metrics.

Do not modify V3 classes, V3 configs, baseline model implementations, dataset pairing/split code, existing checkpoints, or output artifacts.

## Plan Review Record

1. **Goal clarity:** The one-sentence goal is testable through exact V3
   checkpoint reuse, finite forward/backward execution, and the locked full-test
   fidelity/structure metrics.
2. **Change boundary:** The File Map lists every production, test, config,
   launcher, and evaluation file. V3 classes, dataset code, baselines,
   checkpoints, and outputs are explicitly excluded. No project or parent
   `.claude/guard-config.json` exists, so there is no additional edit-guard
   boundary to satisfy.
3. **Dependencies and callers:** The new model is resolved by the existing
   ResShift target loader; the new trainer is added under a new registry key;
   the evaluator flag is backward-compatible; DTCWT is isolated to a pinned
   training/evaluation dependency. Public V3 shapes remain 12 state channels
   and 18 LQ channels.
4. **Rollback:** Every production behavior is selected only by the new V4
   model/trainer/config names. Rollback consists of removing V4-only files and
   the single new trainer registry entry; V3 artifacts remain untouched.
5. **Verification:** Each component follows red-fail, minimal implementation,
   green-pass steps. The final gate covers focused CPU tests, syntax/import
   checks, one-GPU forward/backward, four-rank DDP, checkpoint compatibility,
   and full-test evaluation.
6. **Risks:** Highest risks are attention memory, incorrect non-cyclic window
   boundaries, silent V3 checkpoint mismatch, DTCWT quiet-region instability,
   and extra-training confounding. The plan addresses them with zero residual
   initialization, explicit padding tests, strict compatibility reports,
   active masks, equal-compute controls, and batch/gradient-accumulation rules.

**Review decision:** Plan review passed. Implementation may begin.

## Task 1: Joint Wavelet Band Mixer and Geometry Encoder

**Files:**

- Create: `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/models/resshift/models/wavefront_v4.py`
- Test: `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/tests/test_wavefront_v4.py`

- [ ] **Step 1: Write failing mixer and geometry tests**

Add tests that assert:

```python
def test_joint_wavelet_band_mixer_is_identity_at_initialization():
    module = JointWaveletBandMixer(channels=12, hidden_channels=48)
    x = torch.randn(2, 12, 16, 16)
    torch.testing.assert_close(module(x), x)


def test_geometry_encoder_returns_finite_normal_and_coherence():
    x = torch.linspace(-1, 1, 32).view(1, 1, 1, 32).expand(2, 3, 32, 32)
    geometry = WavefrontGeometryEncoder(eps=1e-6)(x)
    assert geometry.shape == (2, 3, 16, 16)
    assert torch.isfinite(geometry).all()
    assert torch.all((geometry[:, 2] >= 0) & (geometry[:, 2] <= 1))


def test_geometry_encoder_quiet_field_has_zero_coherence():
    geometry = WavefrontGeometryEncoder()(torch.zeros(2, 3, 32, 32))
    torch.testing.assert_close(geometry[:, 2], torch.zeros_like(geometry[:, 2]))
```

- [ ] **Step 2: Run the focused test and verify failure**

Run:

```bash
cd Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked
pytest -q tests/test_wavefront_v4.py
```

Expected: collection fails because `wavefront_v4` does not exist.

- [ ] **Step 3: Implement the mixer and geometry encoder**

Implement the mixer as a zero-initialized residual unit:

```python
class JointWaveletBandMixer(nn.Module):
    def __init__(self, channels=12, hidden_channels=48):
        super().__init__()
        self.in_proj = nn.Conv2d(channels, hidden_channels, 1)
        self.spatial = nn.Conv2d(
            hidden_channels, hidden_channels, 3,
            padding=1, groups=hidden_channels,
        )
        self.out_proj = zero_module(nn.Conv2d(hidden_channels, channels, 1))

    def forward(self, x):
        residual = self.out_proj(F.silu(self.spatial(self.in_proj(x))))
        return x + residual
```

The geometry encoder has this public calculation; private `_smooth` and helper
functions perform grouped convolution and shape-safe resizing:

```python
class WavefrontGeometryEncoder(nn.Module):
    def __init__(self, smooth_kernel_size=5, smooth_sigma=1.0,
                 active_ratio=0.05, coherence_floor=0.05, eps=1e-6):
        super().__init__()
        self.active_ratio = float(active_ratio)
        self.coherence_floor = float(coherence_floor)
        self.eps = float(eps)
        kernel = gaussian_kernel_2d(smooth_kernel_size, smooth_sigma)
        self.register_buffer("smooth_kernel", kernel[None, None])

    def forward(self, pixel_field, output_size=None):
        amplitude = torch.sqrt(
            pixel_field.float().square().sum(1, keepdim=True) + self.eps**2
        )
        grad_x, grad_y = centered_gradients(amplitude)
        jxx = self._smooth(grad_x.square())
        jxy = self._smooth(grad_x * grad_y)
        jyy = self._smooth(grad_y.square())
        tensor = torch.stack(
            (jxx[:, 0], jxy[:, 0], jxy[:, 0], jyy[:, 0]), dim=-1
        ).reshape(pixel_field.shape[0], pixel_field.shape[2], pixel_field.shape[3], 2, 2)
        eigenvalues, eigenvectors = torch.linalg.eigh(tensor)
        normal = eigenvectors[..., 1]
        coherence = (eigenvalues[..., 1] - eigenvalues[..., 0]) / (
            eigenvalues.sum(-1) + self.eps
        )
        active = amplitude[:, 0] >= self.active_ratio * amplitude[:, 0].amax(
            (-2, -1), keepdim=True
        )
        coherence = torch.where(
            active & (coherence >= self.coherence_floor), coherence, 0.0
        )
        geometry = torch.cat((normal.permute(0, 3, 1, 2), coherence[:, None]), 1)
        if output_size is not None:
            geometry = resize_and_renormalize_geometry(geometry, output_size, self.eps)
        return geometry.detach()
```

Requirements: `1x1 -> depthwise 3x3 -> SiLU -> zero 1x1` residual path; fixed centered derivatives; normalized Gaussian smoothing; `torch.linalg.eigh`; inactive/quiet coherence exactly zero; geometry detached; optional bilinear resize to coefficient resolution.

- [ ] **Step 4: Run the focused test and verify pass**

Run the Step 2 command. Expected: three tests pass.

- [ ] **Step 5: Commit Task 1 files only**

```bash
git add wave_movie_new/Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/models/resshift/models/wavefront_v4.py wave_movie_new/Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/tests/test_wavefront_v4.py
git commit -m "feat: add wavefront geometry primitives"
```

## Task 2: Wavefront-Guided Overlapping Attention

**Files:**

- Modify: `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/models/resshift/models/wavefront_v4.py`
- Modify: `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/tests/test_wavefront_v4.py`

- [ ] **Step 1: Add failing shape, identity, and direction tests**

Add:

```python
def test_guided_overlap_attention_preserves_shape_and_is_identity_initially():
    block = WavefrontGuidedOverlapAttention(96, num_heads=3, window_size=8,
                                             overlap_ratio=0.5)
    x = torch.randn(2, 96, 16, 16)
    geometry = torch.zeros(2, 3, 16, 16)
    torch.testing.assert_close(block(x, geometry), x)


def test_direction_bias_prefers_tangential_offset():
    block = WavefrontGuidedOverlapAttention(12, num_heads=3, window_size=4,
                                             overlap_ratio=0.5)
    normal = torch.tensor([1.0, 0.0])
    assert block.direction_penalty(normal, torch.tensor([0.0, 1.0])) < \
           block.direction_penalty(normal, torch.tensor([1.0, 0.0]))
```

Also cover a non-divisible `15 x 17` input to prove padding and crop behavior.

- [ ] **Step 2: Run focused tests and verify failure**

Run the Task 1 pytest command. Expected: missing attention class/method failures.

- [ ] **Step 3: Implement overlapping attention**

Implement `WavefrontGuidedOverlapAttention` with:

- query windows from `F.unfold(kernel_size=8, stride=8)`;
- key/value neighborhoods from `F.unfold(kernel_size=12, stride=8, padding=2)`;
- learned Q/K/V projections, three heads for 96 channels;
- learned relative-position table shaped `[num_heads, 64, 144]` for 8x8
  queries and 12x12 keys;
- sign-invariant squared normal-distance penalty;
- `softplus` directional scalar initialized to 0.1;
- zero-initialized output projection and residual output;
- required `shift_size` support for `0` and `window_size // 2`, implemented by
  non-cyclic padding and cropping rather than wraparound;
- explicit finite/shape validation.

- [ ] **Step 4: Run tests and verify pass**

Expected: all `test_wavefront_v4.py` component tests pass on CPU.

- [ ] **Step 5: Commit Task 2 files only**

Commit message: `feat: add guided overlapping wavefront attention`.

## Task 3: V3-Compatible V4 U-Net Composition

**Files:**

- Modify: `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/models/resshift/models/wavefront_v4.py`
- Modify: `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/tests/test_wavefront_v4.py`

- [ ] **Step 1: Write failing model and checkpoint compatibility tests**

Use a small `image_size=16`, `model_channels=32`, two-level model. Verify:

```python
assert model(x, timesteps, lq=lq).shape == x.shape
assert model.lq_channels == 18
```

Build a V3 model with identical base arguments, load its state dict through
`UNetModelSwinWaveletV4.load_v3_state_dict`, and assert that only keys beginning
with `noisy_joint_mixer`, `lq_joint_mixer`, `prediction_joint_mixer`,
`wavefront_encoder`, `encoder_wavefront_attention`, or
`decoder_wavefront_attention` are missing. With V4 branches zero-initialized,
assert V3 and V4 outputs are close for the same input.

- [ ] **Step 2: Run tests and verify failure**

Expected: `UNetModelSwinWaveletV4` missing.

- [ ] **Step 3: Implement the V4 model wrapper**

Subclass `UNetModelSwinWavelet`. Keep constructor/base state-dict names intact.
Derive physical pixels by de-standardizing `lq[:, :12]` with registered wavelet
statistics and Haar IWT. Insert joint mixers after existing V3 band adapters
and after band heads. Override the U-Net forward traversal so guided attention
runs after the first input block and before the final output head without
modifying the V3 parent implementation.

Expose one strict compatibility method:

```python
def load_v3_state_dict(self, state_dict):
    current = self.state_dict()
    augmented = dict(state_dict)
    for key, value in current.items():
        if key not in augmented and key.startswith(self.v4_state_prefixes):
            augmented[key] = value
    incompatible = self.load_state_dict(augmented, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(format_incompatible_keys(incompatible))
    return {"added_v4_keys": sorted(set(augmented) - set(state_dict))}
```

`load_v3_state_dict` must reject unexpected or shape-mismatched V3 keys and
return a structured compatibility report.

- [ ] **Step 4: Run tests and verify pass**

Expected: component, shape, compatibility, and initial-equivalence tests pass.

- [ ] **Step 5: Commit Task 3 files only**

Commit message: `feat: compose V4 wavefront ResShift denoiser`.

## Task 4: Phase, Coherence, and Polarization Losses

**Files:**

- Create: `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/trainers/wavefront_losses.py`
- Create: `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/tests/test_wavefront_losses.py`
- Create: `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/requirements-pcwg.txt`

- [ ] **Step 1: Pin and verify the DTCWT dependency**

Add exactly:

```text
pytorch-wavelets==1.3.0
```

Check import with:

```bash
python -c "from pytorch_wavelets import DTCWTForward; print('ok')"
```

If missing, install only after requesting the required network/package
permission. Expected output after installation: `ok`.

- [ ] **Step 2: Write failing loss tests**

Cover:

```python
torch.testing.assert_close(phase_loss(target, target), torch.tensor(0.0), atol=1e-5, rtol=0)
assert phase_loss(-target, target) > 0
torch.testing.assert_close(polarization_loss(target, target), torch.tensor(0.0), atol=1e-6, rtol=0)
assert polarization_loss(-target, target) > 1.0
assert coherence_loss(target, target) == 0
assert every_loss(torch.zeros_like(target), torch.zeros_like(target)).isfinite()
```

Backpropagate each nonzero loss and assert finite prediction gradients.

- [ ] **Step 3: Run tests and verify failure**

Run:

```bash
cd Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked
pytest -q tests/test_wavefront_losses.py
```

Expected: module missing.

- [ ] **Step 4: Implement losses and warmup**

Implement `DTCWTPhaseLoss`, `WavefrontCoherenceLoss`,
`PolarizationConsistencyLoss`, and:

```python
def delayed_linear_warmup(epoch, delay=5, duration=15):
    if epoch < delay:
        return 0.0
    return min(1.0, (epoch - delay + 1) / duration)
```

DTCWT configuration is fixed to `J=1`, `near_sym_a`, `qshift_a`, symmetric
mode. Masks and weights are target-derived and detached. Empty masks return a
graph-connected zero (`prediction.sum() * 0`) so backward remains valid.

- [ ] **Step 5: Run tests and verify pass**

Expected: all loss tests pass and gradients are finite.

- [ ] **Step 6: Commit Task 4 files only**

Commit message: `feat: add wavefront phase and physics-aware losses`.

## Task 5: V4 Trainer and V3 Initialization

**Files:**

- Create: `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/trainers/wavelet_resshift_v4.py`
- Modify: `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/trainers/__init__.py`
- Create: `Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/tests/test_wavelet_resshift_v4_trainer.py`

- [ ] **Step 1: Write failing trainer configuration tests**

Construct the trainer with `__new__` for pure helper tests. Verify:

- `WaveletResshiftV4` maps to `WaveletResshiftV4Trainer`;
- configured phase/coherence/polarization weights are nonnegative;
- default band weights are exactly `[1,1,1,1]`;
- warmup coefficients are 0 before delay and 1 after completion;
- V3 model-only checkpoint loading does not set `start_epoch=301` or load the
  old optimizer state.

- [ ] **Step 2: Run test and verify failure**

Expected: trainer module/registry key missing.

- [ ] **Step 3: Implement trainer initialization and build path**

Subclass `WaveletResshiftTrainer`. In `build_model`, call the parent then set
the V4 model wavelet statistics from the registered buffers. Read a dedicated
`wavefront_v4` config section with exact keys:

```yaml
pretrained_v3_path: /data1/user/lz/wave_movie_new/outputs/nz_wavefield_wavelet_resshift_xyz_4x_v3_offset2_f5to79_20260727_040452/best_model.pth
phase_weight: 0.002
coherence_weight: 0.003
polarization_weight: 0.001
loss_delay_epochs: 5
loss_warmup_epochs: 15
```

After `BaseTrainer` initialization, load only V3 model weights when
`pretrained_v3_path` is set. Do not load V3 optimizer, scheduler, scaler, or
epoch. Register `WaveletResshiftV4` without altering `WaveletResshift`.

- [ ] **Step 4: Implement the V4 training loss path**

Reuse the V3 batch preparation and diffusion call. Replace auxiliary terms by
pixel L1 plus warmup-weighted phase/coherence/polarization. Log raw and weighted
values, active counts, warmup factor, and gradient diagnostics. Preserve AMP,
checkpointing, DDP, gradient clipping, scheduler behavior, inference, and full
image reconstruction.

- [ ] **Step 5: Run focused and existing trainer tests**

Run:

```bash
cd Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked
pytest -q tests/test_wavelet_resshift_v4_trainer.py tests/test_base_trainer_checkpoint.py
```

Expected: all pass.

- [ ] **Step 6: Commit Task 5 files only**

Commit message: `feat: add Wavelet ResShift V4 trainer`.

## Task 6: Configuration and Four-GPU Launcher

**Files:**

- Create: `configs/nz_wavefield_wavelet_resshift_xyz_4x_v4.yaml`
- Create: `run_nz_wavelet_resshift_xyz_4gpu_v4.sh`
- Create: `run_nz_pcwg_schedule_gate.sh`
- Create: `tools/generate_pcwg_schedule_configs.py`
- Create: `tests/test_nz_wavelet_resshift_v4_config.py`

- [ ] **Step 1: Write failing configuration test**

Parse the YAML and assert:

- dataset root ends with `eventsplit_aligned_offset2_f5to79_seed42`;
- `max_frame=80`, `temporal_window=1`, `patch_size=64`;
- model name is `WaveletResshiftV4`;
- target is `models.resshift.models.wavefront_v4.UNetModelSwinWaveletV4`;
- `lq_channels=18`, `wavelet_aux_channels=6`;
- equal band weights and `relative_l2_weight=0.05`;
- pixel-only base composite loss;
- provisional full-run schedule is explicitly marked and training is blocked
  until the S0-S4 selector writes the validation-selected schedule;
- V3 pretrained checkpoint exists;
- launcher default physical GPUs are `0,1,2,3` and output name contains `v4`.

- [ ] **Step 2: Run test and verify failure**

Run `pytest -q tests/test_nz_wavelet_resshift_v4_config.py`. Expected: files
missing.

- [ ] **Step 3: Add the frozen first V4 config**

Copy data and wavelet statistics from the actual final V3 resolved config, not
the stale source template. Set `model.name=WaveletResshiftV4`, V4 target,
`epochs=160`, `load_ckpt=false`, and a distinct output name. Add explicit
architecture switches for mixers, overlap attention, and direction bias. Keep
train/eval batches at 64 unless the GPU smoke test proves OOM. Mark the
schedule as provisional until the validation gate records its selection.

- [ ] **Step 4: Add the launcher**

Use `PHYS_GPUS=${PHYS_GPUS:-0,1,2,3}`, verify dataset manifest and V3 checkpoint,
copy config into a timestamped V4 output directory, run four-rank `torchrun`,
and evaluate all 1,725 test samples. Refuse to start if the config still marks
the schedule provisional. Do not launch training from a test.

- [ ] **Step 5: Add the S0-S4 schedule gate**

`tools/generate_pcwg_schedule_configs.py` must emit the five schedule candidates
from the design with architecture switches off, equal band weights, all new
loss weights zero, identical 30-epoch budgets, and validation-only selection.
`run_nz_pcwg_schedule_gate.sh` runs the candidates into isolated output
directories and writes one `schedule_selection.json` containing raw validation
metrics, z-scores, `S_fid`, and the winning `T/p/kappa`. It must not evaluate
test events.

- [ ] **Step 6: Run config test and shell syntax checks**

Run:

```bash
pytest -q tests/test_nz_wavelet_resshift_v4_config.py
bash -n run_nz_wavelet_resshift_xyz_4gpu_v4.sh
bash -n run_nz_pcwg_schedule_gate.sh
```

Expected: pass and exit 0.

- [ ] **Step 7: Commit Task 6 files only**

Commit message: `feat: configure NZ wavefront ResShift V4`.

## Task 7: Structure Metrics and Evaluation Integration

**Files:**

- Create: `tools/wavefront_structure_metrics.py`
- Create: `tests/test_wavefront_structure_metrics.py`
- Modify: `tools/evaluate_nz_wavelet_resshift.py`

- [ ] **Step 1: Write failing synthetic metric tests**

Use a synthetic circular/ridge field. Verify identical prediction yields zero
phase/orientation/ridge error; a two-pixel translation increases ridge Chamfer
distance; splitting a ridge increases fragmentation; empty active fields
increment an invalid counter and return no artificial zero score.

- [ ] **Step 2: Run tests and verify failure**

Run `pytest -q tests/test_wavefront_structure_metrics.py`. Expected: module
missing.

- [ ] **Step 3: Implement reusable metrics**

Implement NumPy/SciPy/scikit-image functions for DTCWT phase error,
structure-tensor orientation error, target-normal ridge extraction, symmetric
Chamfer distance, skeleton component density, and valid-count aggregation.
Use fixed target-derived thresholds and 8-connectivity.

- [ ] **Step 4: Integrate behind an explicit evaluator flag**

Add `--structure-metrics` to the existing evaluator. Preserve old payloads
when the flag is absent. When present, add per-sample records, aggregate valid
counts, and V4 metric summaries. A missing `pytorch-wavelets` dependency must
raise a direct installation message.

- [ ] **Step 5: Run tests and CLI help smoke check**

Run:

```bash
pytest -q tests/test_wavefront_structure_metrics.py
python tools/evaluate_nz_wavelet_resshift.py --help
```

Expected: tests pass and `--structure-metrics` appears in help.

- [ ] **Step 6: Commit Task 7 files only**

Commit message: `feat: evaluate wavefront phase and connectivity`.

## Task 8: Paper Representation Analyses

**Files:**

- Create: `tools/analyze_pcwg_representation.py`
- Create: `tests/test_analyze_pcwg_representation.py`

- [ ] **Step 1: Write failing numerical-analysis tests**

Create small deterministic fields and assert that identity translation has
zero shift sensitivity, standardized covariance has lower condition number
than a deliberately ill-scaled covariance, and off-diagonal covariance energy
is zero for independent synthetic bands but positive after deterministic band
mixing.

- [ ] **Step 2: Run tests and verify failure**

Run `pytest -q tests/test_analyze_pcwg_representation.py`. Expected: analysis
module missing.

- [ ] **Step 3: Implement the three analyses**

Implement:

```python
def transform_shift_sensitivity(field, transform, dy, dx):
    shifted_field = shift_without_wrap(field, dy, dx)
    reference = shift_coefficients_without_wrap(transform(field), dy, dx)
    return relative_l2(transform(shifted_field), reference)


def covariance_condition_number(samples, eps=1e-12):
    covariance = np.cov(samples, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(covariance)
    return float(eigenvalues[-1] / max(eigenvalues[0], eps))


def off_diagonal_covariance_energy(samples):
    covariance = np.cov(samples, rowvar=False)
    off_diagonal = covariance - np.diag(np.diag(covariance))
    return float(
        np.linalg.norm(off_diagonal) / max(np.linalg.norm(covariance), 1e-12)
    )
```

The CLI compares Haar, `bior1.3`, and DTCWT with one fixed sample budget and
seed, reports unstandardized/standardized condition numbers, and uses forward
hooks to capture V4 joint-mixer inputs/outputs for cross-band covariance.

- [ ] **Step 4: Run tests and a CLI help smoke check**

Run:

```bash
pytest -q tests/test_analyze_pcwg_representation.py
python tools/analyze_pcwg_representation.py --help
```

Expected: tests pass and the CLI lists transform, condition-number, and
cross-band analysis options.

- [ ] **Step 5: Commit Task 8 files only**

Commit message: `feat: analyze wavelet conditioning and shift sensitivity`.

## Task 9: Full Verification and GPU Smoke Test

**Files:** No new production files unless verification exposes a defect.

- [ ] **Step 1: Run all focused CPU tests**

```bash
cd Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked
pytest -q tests/test_wavefront_v4.py tests/test_wavefront_losses.py \
  tests/test_wavelet_resshift_v4_trainer.py tests/test_base_trainer_checkpoint.py
cd /data1/user/lz/wave_movie_new
pytest -q tests/test_nz_wavelet_resshift_v4_config.py \
  tests/test_wavefront_structure_metrics.py tests/test_analyze_pcwg_representation.py
```

Expected: zero failures.

- [ ] **Step 2: Run import, syntax, and config construction checks**

```bash
python -m py_compile \
  Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/models/resshift/models/wavefront_v4.py \
  Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/trainers/wavefront_losses.py \
  Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/trainers/wavelet_resshift_v4.py \
  tools/wavefront_structure_metrics.py tools/analyze_pcwg_representation.py \
  tools/generate_pcwg_schedule_configs.py
bash -n run_nz_wavelet_resshift_xyz_4gpu_v4.sh
bash -n run_nz_pcwg_schedule_gate.sh
```

Expected: exit 0.

- [ ] **Step 3: Run one-GPU forward/backward smoke test**

Use a temporary resolved config with `distribute=false`, one batch, and no
training output overwrite. Verify forward, all loss terms, backward, optimizer
step, inference shape, finite tensors, and peak memory. Expected: exit 0 and no
CUDA OOM.

- [ ] **Step 4: Run a four-rank DDP one-batch smoke test**

Use GPUs `0,1,2,3`, a temporary output directory, and stop after one optimizer
step through a dedicated smoke entry point. Verify all four ranks initialize,
all new parameter gradients synchronize, and checkpoint save/load works.

- [ ] **Step 5: Review the complete diff against the design**

Confirm no V3 behavior changed, no dataset protocol changed, V3 state loading
is strict, public LQ remains 18 channels, phase is DTCWT-based, structure terms
warm up, and evaluation thresholds are model-independent.

- [ ] **Step 6: Commit any verification-only fix, then start the full run**

Start `run_nz_wavelet_resshift_xyz_4gpu_v4.sh` only after Steps 1-5 pass.
Record output directory, process IDs, GPU mapping, initial loss values, and
first validation checkpoint. Do not claim training success until the process
finishes and full-test metrics are generated.
