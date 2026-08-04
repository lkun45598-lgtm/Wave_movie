# Physical Wavefield Metrics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> `superpowers:executing-plans` to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add one model-independent physical-wavefield metric module and wire
it into the existing Wavelet-ResShift full-field evaluator without changing
training-time metric behavior or rerunning the 500-sample evaluation.

**Architecture:** A new package-level `evaluation` module owns validation and
all scalar physical metrics for NumPy `H x W x C` arrays. The existing command
line evaluator continues to own inference, sample selection, aggregation, and
JSON serialization, but delegates per-sample metric calculation to the shared
module.

**Tech Stack:** Python 3, NumPy, scikit-image, standard-library `unittest`,
existing Wavelet-ResShift evaluation pipeline.

---

## File Structure

- Create `wavelet_resshift/evaluation/__init__.py` to expose the stable public
  physical-metric API.
- Create `wavelet_resshift/evaluation/physical_metrics.py` to validate inputs,
  compute scalar component metrics, compute CSI values, and build metric
  metadata.
- Modify `scripts/evaluate_nz_wavelet_resshift.py` to import the shared module,
  accept CSI thresholds, and store metric configuration in JSON.
- Use `/tmp/wavelet_resshift_metric_checks/test_physical_metrics.py` for
  temporary test-first verification. Do not add a public `tests/` directory.
- Keep `wavelet_resshift/utils/metrics.py`, existing result JSON files,
  checkpoints, plotting scripts, and figures unchanged.

### Task 1: Specify the Public Metric API with Failing Tests

**Files:**

- Create temporarily: `/tmp/wavelet_resshift_metric_checks/test_physical_metrics.py`
- Expected missing module: `wavelet_resshift/evaluation/physical_metrics.py`

- [ ] **Step 1: Write the failing identity and metric-key tests**

```python
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path("/data1/user/lz/wavelet_resshift")
sys.path.insert(0, str(PROJECT_ROOT))

from wavelet_resshift.evaluation.physical_metrics import (
    DEFAULT_CSI_THRESHOLDS,
    compute_sample_metrics,
)


class PhysicalMetricTests(unittest.TestCase):
    def test_identical_fields_have_perfect_similarity(self):
        grid = np.arange(64, dtype=np.float64).reshape(8, 8)
        field = np.stack((grid, grid * 2.0, -grid), axis=-1)
        records = compute_sample_metrics(field, field)
        self.assertEqual(len(records), 3)
        for record in records:
            self.assertEqual(record["mse"], 0.0)
            self.assertEqual(record["mae"], 0.0)
            self.assertEqual(record["rmse"], 0.0)
            self.assertAlmostEqual(record["ssim"], 1.0)
            self.assertAlmostEqual(record["corr"], 1.0)
            self.assertAlmostEqual(record["csi_005"], 1.0)
            self.assertAlmostEqual(record["csi_010"], 1.0)
            self.assertAlmostEqual(record["csi_020"], 1.0)
            self.assertEqual(record["spectral_low"], 0.0)
            self.assertEqual(record["spectral_mid"], 0.0)
            self.assertEqual(record["spectral_high"], 0.0)

    def test_default_thresholds_are_release_values(self):
        self.assertEqual(DEFAULT_CSI_THRESHOLDS, (0.05, 0.10, 0.20))
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run:

```bash
python -m unittest -v /tmp/wavelet_resshift_metric_checks/test_physical_metrics.py
```

Expected: import failure because `wavelet_resshift.evaluation` does not exist.

### Task 2: Implement the Shared Physical Metric Module

**Files:**

- Create: `wavelet_resshift/evaluation/__init__.py`
- Create: `wavelet_resshift/evaluation/physical_metrics.py`
- Test temporarily: `/tmp/wavelet_resshift_metric_checks/test_physical_metrics.py`

- [ ] **Step 1: Add failing analytical CSI and validation tests**

```python
from wavelet_resshift.evaluation.physical_metrics import (
    critical_success_index,
    validate_csi_thresholds,
)


def test_known_csi_overlap(self):
    target = np.array([[1.0, 1.0], [0.0, 0.0]])
    prediction = np.array([[1.0, 0.0], [1.0, 0.0]])
    self.assertAlmostEqual(
        critical_success_index(prediction, target, 0.5),
        1.0 / 3.0,
    )

def test_missed_event_has_zero_csi(self):
    target = np.array([[1.0, 0.0], [0.0, 0.0]])
    prediction = np.zeros_like(target)
    self.assertEqual(critical_success_index(prediction, target, 0.5), 0.0)

def test_invalid_thresholds_are_rejected(self):
    for thresholds in ((), (0.0,), (1.0,), (-0.1,), (0.1, 0.1)):
        with self.subTest(thresholds=thresholds):
            with self.assertRaises(ValueError):
                validate_csi_thresholds(thresholds)

def test_invalid_fields_are_rejected(self):
    target = np.zeros((8, 8, 3), dtype=np.float64)
    with self.assertRaises(ValueError):
        compute_sample_metrics(np.zeros((8, 8, 2)), target)
    invalid = target.copy()
    invalid[0, 0, 0] = np.nan
    with self.assertRaises(ValueError):
        compute_sample_metrics(invalid, target)
```

- [ ] **Step 2: Implement threshold validation and stable field validation**

Implement these public functions and constants:

```python
DEFAULT_CSI_THRESHOLDS = (0.05, 0.10, 0.20)

def validate_csi_thresholds(thresholds):
    """Return unique ascending fractions strictly between zero and one."""

def validate_wavefields(prediction, target):
    """Return float64 HWC arrays after shape and finite-value checks."""
```

Requirements:

- Require non-empty unique threshold fractions in `(0, 1)`.
- Require matching three-dimensional `H x W x C` shapes.
- Require spatial dimensions of at least `3 x 3` and a positive channel count.
- Reject NaN and infinite values with `ValueError`.

- [ ] **Step 3: Implement component-level metrics**

Create `wavelet_resshift/evaluation/physical_metrics.py` with this complete
minimal implementation:

```python
"""Model-independent metrics for decoded physical wavefields."""

import numpy as np
from skimage.metrics import structural_similarity


DEFAULT_CSI_THRESHOLDS = (0.05, 0.10, 0.20)
_EPSILON = np.finfo(np.float64).eps


def _csi_key(threshold_fraction):
    scaled = int(round(float(threshold_fraction) * 1000.0))
    return f"csi_{scaled:03d}"


def validate_csi_thresholds(thresholds):
    values = tuple(float(value) for value in thresholds)
    if not values:
        raise ValueError("at least one CSI threshold is required")
    if any(not np.isfinite(value) or not 0.0 < value < 1.0 for value in values):
        raise ValueError("CSI thresholds must be finite fractions between zero and one")
    if any(abs(value * 1000.0 - round(value * 1000.0)) > 1e-9 for value in values):
        raise ValueError("CSI thresholds must be representable to three decimal places")
    ordered = tuple(sorted(values))
    if len(set(ordered)) != len(ordered):
        raise ValueError("CSI thresholds must be unique")
    return ordered


def validate_wavefields(prediction, target):
    prediction_array = np.asarray(prediction, dtype=np.float64)
    target_array = np.asarray(target, dtype=np.float64)
    if prediction_array.shape != target_array.shape:
        raise ValueError("prediction and target must have identical shapes")
    if prediction_array.ndim != 3:
        raise ValueError("wavefields must use H x W x C layout")
    if min(prediction_array.shape[:2]) < 3 or prediction_array.shape[2] < 1:
        raise ValueError("wavefields require at least a 3 x 3 grid and one component")
    if not np.isfinite(prediction_array).all() or not np.isfinite(target_array).all():
        raise ValueError("prediction and target must contain only finite values")
    return prediction_array, target_array


def _validate_component_fields(prediction, target):
    prediction_array = np.asarray(prediction, dtype=np.float64)
    target_array = np.asarray(target, dtype=np.float64)
    if prediction_array.shape != target_array.shape or prediction_array.ndim != 2:
        raise ValueError("component fields must have identical H x W shapes")
    if not np.isfinite(prediction_array).all() or not np.isfinite(target_array).all():
        raise ValueError("component fields must contain only finite values")
    return prediction_array, target_array


def correlation(prediction, target):
    prediction_array, target_array = _validate_component_fields(prediction, target)
    prediction_flat = prediction_array.reshape(-1)
    target_flat = target_array.reshape(-1)
    if prediction_flat.std() < 1e-12 or target_flat.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(prediction_flat, target_flat)[0, 1])


def spectral_relative_errors(prediction, target):
    prediction_array, target_array = _validate_component_fields(prediction, target)
    height, width = target_array.shape
    frequency_y = np.fft.fftfreq(height)[:, None]
    frequency_x = np.fft.rfftfreq(width)[None, :]
    radius = np.sqrt(frequency_y * frequency_y + frequency_x * frequency_x)
    prediction_power = np.abs(np.fft.rfft2(prediction_array, norm="ortho")) ** 2
    target_power = np.abs(np.fft.rfft2(target_array, norm="ortho")) ** 2
    bands = {
        "spectral_low": radius < 0.15,
        "spectral_mid": (radius >= 0.15) & (radius < 0.30),
        "spectral_high": radius >= 0.30,
    }
    errors = {}
    for name, mask in bands.items():
        denominator = float(target_power[mask].sum())
        numerator = float(np.abs(prediction_power[mask] - target_power[mask]).sum())
        errors[name] = numerator / max(denominator, 1e-20)
    return errors


def critical_success_index(prediction, target, threshold_fraction):
    prediction_array, target_array = _validate_component_fields(prediction, target)
    threshold = validate_csi_thresholds((threshold_fraction,))[0]
    target_peak = float(np.max(np.abs(target_array)))
    if target_peak <= _EPSILON:
        return 1.0 if float(np.max(np.abs(prediction_array))) <= _EPSILON else 0.0
    physical_threshold = threshold * target_peak
    prediction_event = np.abs(prediction_array) >= physical_threshold
    target_event = np.abs(target_array) >= physical_threshold
    true_positive = int(np.count_nonzero(prediction_event & target_event))
    false_positive = int(np.count_nonzero(prediction_event & ~target_event))
    false_negative = int(np.count_nonzero(~prediction_event & target_event))
    return float(true_positive / (true_positive + false_positive + false_negative))


def compute_component_metrics(
    prediction,
    target,
    csi_thresholds=DEFAULT_CSI_THRESHOLDS,
):
    prediction_array, target_array = _validate_component_fields(prediction, target)
    thresholds = validate_csi_thresholds(csi_thresholds)
    difference = prediction_array - target_array
    mse = float(np.mean(difference**2))
    mae = float(np.mean(np.abs(difference)))
    rmse = float(np.sqrt(mse))
    data_range = float(target_array.max() - target_array.min())
    if data_range <= _EPSILON:
        psnr = 0.0
    elif mse == 0.0:
        psnr = float(20.0 * np.log10(data_range / np.sqrt(_EPSILON)))
    else:
        psnr = float(20.0 * np.log10(data_range / rmse))
    window_size = min(7, min(target_array.shape))
    if window_size % 2 == 0:
        window_size -= 1
    ssim = float(
        structural_similarity(
            target_array,
            prediction_array,
            data_range=max(data_range, _EPSILON),
            win_size=window_size,
        )
    )
    target_std = float(target_array.std())
    record = {
        "mse": mse,
        "mae": mae,
        "rmse": rmse,
        "psnr": psnr,
        "ssim": ssim,
        "corr": correlation(prediction_array, target_array),
        "std_ratio": (
            float(prediction_array.std() / target_std)
            if target_std >= 1e-12
            else 0.0
        ),
    }
    record.update(spectral_relative_errors(prediction_array, target_array))
    for threshold in thresholds:
        record[_csi_key(threshold)] = critical_success_index(
            prediction_array,
            target_array,
            threshold,
        )
    return record


def compute_sample_metrics(
    prediction,
    target,
    csi_thresholds=DEFAULT_CSI_THRESHOLDS,
):
    prediction_array, target_array = validate_wavefields(prediction, target)
    thresholds = validate_csi_thresholds(csi_thresholds)
    return [
        compute_component_metrics(
            prediction_array[..., channel],
            target_array[..., channel],
            thresholds,
        )
        for channel in range(target_array.shape[-1])
    ]


def metric_configuration(csi_thresholds=DEFAULT_CSI_THRESHOLDS):
    thresholds = validate_csi_thresholds(csi_thresholds)
    return {
        "input_space": "decoded physical wavefield",
        "psnr_data_range": "per-sample, per-component HR max minus min",
        "ssim_implementation": "skimage.metrics.structural_similarity",
        "spectral_bands": {
            "low": "normalized radial frequency < 0.15",
            "mid": "0.15 <= normalized radial frequency < 0.30",
            "high": "normalized radial frequency >= 0.30",
        },
        "csi": {
            "event_definition": "abs(field) >= threshold",
            "threshold_reference": "per-sample, per-component max(abs(HR))",
            "threshold_fractions": list(thresholds),
            "metric_fields": [_csi_key(value) for value in thresholds],
        },
    }


__all__ = [
    "DEFAULT_CSI_THRESHOLDS",
    "compute_component_metrics",
    "compute_sample_metrics",
    "correlation",
    "critical_success_index",
    "metric_configuration",
    "spectral_relative_errors",
    "validate_csi_thresholds",
    "validate_wavefields",
]
```

Requirements:

- Compute MSE, MAE, RMSE, PSNR, SSIM, correlation, standard-deviation ratio,
  three spectral errors, and one CSI field per threshold.
- Use `skimage.metrics.structural_similarity` with the HR component range.
- Preserve existing spectral band boundaries and formulas.
- Format threshold `0.05` as `csi_005`, `0.10` as `csi_010`, and `0.20` as
  `csi_020`; reject fractions that cannot be represented unambiguously to
  three decimal places.
- Return only built-in `float` values so the result is JSON serializable.
- Return finite values for all supported degenerate inputs.

- [ ] **Step 4: Export the stable package API**

`wavelet_resshift/evaluation/__init__.py` exports:

```python
from .physical_metrics import (
    DEFAULT_CSI_THRESHOLDS,
    compute_sample_metrics,
    metric_configuration,
    validate_csi_thresholds,
)
```

- [ ] **Step 5: Run the focused tests and verify GREEN**

Run:

```bash
python -m unittest -v /tmp/wavelet_resshift_metric_checks/test_physical_metrics.py
```

Expected: all physical metric tests pass.

- [ ] **Step 6: Commit the shared metric module**

```bash
git add wavelet_resshift/evaluation
git commit -m "feat: add physical wavefield metrics"
```

### Task 3: Integrate Metrics into the Full-Field Evaluator

**Files:**

- Modify: `scripts/evaluate_nz_wavelet_resshift.py`
- Test temporarily: `/tmp/wavelet_resshift_metric_checks/test_physical_metrics.py`

- [ ] **Step 1: Add a failing evaluator-source integration test**

Append a test that reads the evaluator source without constructing a model:

```python
def test_evaluator_declares_shared_metrics_and_csi_cli(self):
    source = (
        PROJECT_ROOT / "scripts/evaluate_nz_wavelet_resshift.py"
    ).read_text(encoding="utf-8")
    self.assertIn("compute_sample_metrics", source)
    self.assertIn('"--csi-thresholds"', source)
    self.assertIn('"metric_configuration"', source)
```

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```bash
python -m unittest -v \
  /tmp/wavelet_resshift_metric_checks/test_physical_metrics.py
```

Expected: the source integration test fails because the evaluator still owns
the old `sample_metrics` implementation and has no CSI argument.

- [ ] **Step 3: Replace local scalar metric functions with shared imports**

After adding `PROJECT_ROOT` to `sys.path`, import:

```python
from wavelet_resshift.evaluation.physical_metrics import (
    DEFAULT_CSI_THRESHOLDS,
    compute_sample_metrics,
    metric_configuration,
    validate_csi_thresholds,
)
```

Remove the duplicate local `correlation`, `spectral_relative_errors`, and
`sample_metrics` functions. Keep `summarize` in the CLI because aggregation is
part of the evaluation workflow rather than an individual metric definition.

- [ ] **Step 4: Add CSI threshold CLI configuration**

Add the argument:

```python
parser.add_argument(
    "--csi-thresholds",
    nargs="+",
    type=float,
    default=list(DEFAULT_CSI_THRESHOLDS),
    metavar="FRACTION",
    help=(
        "CSI event thresholds as fractions of each HR component's absolute "
        "peak (default: 0.05 0.10 0.20)."
    ),
)
```

Validate once after parsing and pass the resulting tuple to every
`compute_sample_metrics` call.

- [ ] **Step 5: Record metric semantics in the JSON payload**

Add:

```python
"metric_configuration": metric_configuration(csi_thresholds),
```

Keep all existing payload fields and output paths unchanged.

Replace the existing sample-loop call with:

```python
records.append(
    compute_sample_metrics(
        result["sr"],
        result["hr"],
        csi_thresholds,
    )
)
```

- [ ] **Step 6: Run focused tests and compile the modified files**

Run:

```bash
python -m unittest -v /tmp/wavelet_resshift_metric_checks/test_physical_metrics.py
python -m py_compile \
  wavelet_resshift/evaluation/__init__.py \
  wavelet_resshift/evaluation/physical_metrics.py \
  scripts/evaluate_nz_wavelet_resshift.py
```

Expected: all tests pass and compilation produces no output.

- [ ] **Step 7: Commit evaluator integration**

```bash
git add scripts/evaluate_nz_wavelet_resshift.py
git commit -m "feat: integrate complete physical metrics"
```

### Task 4: Perform Release-Scope Verification

**Files:**

- Verify: `docs/PHYSICAL_METRICS.md`
- Verify: `scripts/plot_wavefield_horizontal_comparisons.py`
- Verify: `scripts/plot_wavefield_model_comparisons.py`
- Verify: `scripts/02_plot_wavefield_snapshots_direct.py`
- Verify: `scripts/viz_nz_wavelet_resshift_multiframe.py`
- Verify unchanged: `results/metrics/physical_metrics_test500.json`

- [ ] **Step 1: Run the complete temporary metric check suite**

```bash
python -m unittest -v /tmp/wavelet_resshift_metric_checks/test_physical_metrics.py
```

Expected: all tests pass with no warnings or errors.

- [ ] **Step 2: Verify JSON-safe output on synthetic data**

Run:

```bash
PYTHONPATH=/data1/user/lz/wavelet_resshift python -c '
import json
import numpy as np
from wavelet_resshift.evaluation import compute_sample_metrics, metric_configuration
grid = np.arange(192, dtype=np.float64).reshape(8, 8, 3)
payload = {"metrics": compute_sample_metrics(grid, grid), "metric_configuration": metric_configuration()}
print(json.dumps(payload, allow_nan=False))
'
```

Expected: serialization succeeds and prints finite metric values.

- [ ] **Step 3: Verify the plotting release files remain tracked**

```bash
git ls-files \
  scripts/02_plot_wavefield_snapshots_direct.py \
  scripts/plot_wavefield_horizontal_comparisons.py \
  scripts/plot_wavefield_model_comparisons.py \
  scripts/viz_nz_wavelet_resshift_multiframe.py \
  results/figures
```

Expected: all four plotting entry points and both final PNG/JSON figure pairs
are listed.

- [ ] **Step 4: Verify no generated results changed**

```bash
git status --short
git diff --check
git diff -- results/metrics results/figures
```

Expected: no metrics result or figure diff is present.

- [ ] **Step 5: Review release diff and commit status**

```bash
git log -4 --oneline --decorate
git status --short --branch
```

Expected: the physical-metric module and evaluator integration are committed;
the branch is clean and ahead of `origin/final` only by the new local commits.

The implementation is complete after these checks. Pushing to GitHub remains a
separate explicit release action.
