# Main-Model Figure Refresh Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Regenerate every Wavelet-ResShift result figure from the authoritative C2 checkpoint and express all plotted fields as displacement responses in mm with PGD/$T_{\mathrm{PGD}}$ terminology.

**Architecture:** Add one small provenance/terminology contract, update the existing reconstruction and plotting scripts to use it, and reconstruct only the C2 Wavelet-ResShift event volumes while retaining the approved baseline arrays. Write caches and figures to dated refresh directories, validate them, then point the manuscript at the validated assets.

**Tech Stack:** Python 3.10, PyTorch, NumPy, SciPy, Matplotlib, Pillow, pytest, LaTeX.

---

### Task 1: Define And Test The Figure-Refresh Contract

**Files:**
- Create: `scripts/figure_refresh_contract.py`
- Create: `tests/test_main_model_figure_refresh.py`

- [ ] **Step 1: Write failing provenance and terminology tests**

Add tests that require the exact main run, displacement display labels, and
cache provenance validation:

```python
from pathlib import Path
import numpy as np
import pytest

from scripts.figure_refresh_contract import (
    MAIN_CHECKPOINT,
    MAIN_RUN_DIR,
    COMPONENT_DISPLAY,
    assert_c2_cache,
)


def test_main_checkpoint_is_c2_no_wavefront():
    assert MAIN_RUN_DIR.as_posix().endswith(
        "outputs/ablation/c2_no_wavefront_20260808_074238"
    )
    assert MAIN_CHECKPOINT == MAIN_RUN_DIR / "best_model.pth"
    assert MAIN_CHECKPOINT.is_file()


def test_component_labels_are_displacement():
    assert COMPONENT_DISPLAY == {"Vx": r"$u_x$", "Vy": r"$u_y$", "Vz": r"$u_z$"}


def test_cache_rejects_wrong_checkpoint(tmp_path: Path):
    cache = tmp_path / "volume_case.npz"
    np.savez(cache, checkpoint=np.array("old/best_model.pth"))
    with pytest.raises(ValueError, match="checkpoint provenance"):
        assert_c2_cache(cache)
```

- [ ] **Step 2: Run the focused test and verify it fails**

Run:

```bash
/home/lz/miniconda3/envs/pytorch/bin/python -m pytest \
  tests/test_main_model_figure_refresh.py -q
```

Expected: collection fails because `scripts.figure_refresh_contract` does not
exist.

- [ ] **Step 3: Implement the shared contract**

Create constants resolved from the repository root and strict cache checking:

```python
from pathlib import Path
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAIN_RUN_DIR = ROOT / "outputs/ablation/c2_no_wavefront_20260808_074238"
MAIN_CONFIG = MAIN_RUN_DIR / "config.yaml"
MAIN_CHECKPOINT = MAIN_RUN_DIR / "best_model.pth"
COMPONENT_DISPLAY = {"Vx": r"$u_x$", "Vy": r"$u_y$", "Vz": r"$u_z$"}
DISPLACEMENT_SCALE_TO_MM = 1000.0
DISPLAY_UNITS = "mm"


def checkpoint_sha256(path: Path = MAIN_CHECKPOINT) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assert_c2_cache(path: Path) -> None:
    with np.load(path, allow_pickle=False) as payload:
        recorded = str(np.asarray(payload["checkpoint"]).item())
    if Path(recorded).resolve() != MAIN_CHECKPOINT.resolve():
        raise ValueError(f"checkpoint provenance mismatch: {recorded}")
```

- [ ] **Step 4: Run the focused tests**

Run the command from Step 2. Expected: all tests pass.

- [ ] **Step 5: Commit the contract**

```bash
git add scripts/figure_refresh_contract.py tests/test_main_model_figure_refresh.py
git commit -m "test: define C2 figure refresh contract"
```

### Task 2: Refresh Only The Main-Model Event Volumes

**Files:**
- Create: `scripts/refresh_c2_figure_volumes.py`
- Modify: `tests/test_main_model_figure_refresh.py`

- [ ] **Step 1: Add failing volume-alignment tests**

Test a helper named `write_refreshed_volume` with synthetic arrays. Require it
to retain `HR`, all baseline `model_*` arrays and metadata from the source
cache, replace only `model_Wavelet-ResShift`, add checkpoint/config/hash
metadata, and reject a prediction whose shape differs from `HR`.

```python
def test_refresh_replaces_only_wavelet_volume(tmp_path):
    old = tmp_path / "old.npz"
    new = tmp_path / "new.npz"
    hr = np.zeros((2, 4, 5, 3), np.float32)
    np.savez(old, HR=hr, dt=4.0, model_EDM=hr + 1, model_Wavelet-ResShift=hr + 2)
    write_refreshed_volume(old, new, hr + 3, Path("config.yaml"), Path("best_model.pth"), "abc")
    with np.load(new, allow_pickle=False) as out:
        np.testing.assert_array_equal(out["model_EDM"], hr + 1)
        np.testing.assert_array_equal(out["model_Wavelet-ResShift"], hr + 3)
```

- [ ] **Step 2: Verify the new tests fail**

Run the focused pytest command. Expected: import or missing-function failure.

- [ ] **Step 3: Implement sharded C2 reconstruction**

Build the trainer only from `MAIN_RUN_DIR`, obtain the ordered held-out event
list from the test dataset, select events by `event_index % num_shards ==
shard_index`, reconstruct frames 5--59 with the existing full-field patch
method, and call `write_refreshed_volume`. Use:

```python
SOURCE_CACHE_DIR = ROOT / "results/metrics/geophysics_latest"
REFRESH_CACHE_DIR = ROOT / "results/metrics/geophysics_c2_displacement_20260908"
```

Each output NPZ must contain:

```python
checkpoint=np.array(str(MAIN_CHECKPOINT.resolve())),
config=np.array(str(MAIN_CONFIG.resolve())),
checkpoint_sha256=np.array(checkpoint_sha256()),
field_quantity=np.array("displacement"),
stored_units=np.array("m"),
display_units=np.array("mm"),
```

The writer must use a temporary file in the destination directory and rename
it only after the NPZ can be reopened and validated.

- [ ] **Step 4: Run tests and a one-event smoke reconstruction**

Run:

```bash
/home/lz/miniconda3/envs/pytorch/bin/python -m pytest \
  tests/test_main_model_figure_refresh.py -q
CUDA_VISIBLE_DEVICES=0 /home/lz/miniconda3/envs/pytorch/bin/python \
  scripts/refresh_c2_figure_volumes.py --case S1.HNCZ --overwrite
```

Expected: tests pass; the S1.HNCZ cache records the exact C2 checkpoint, has
shape `[55,200,148,3]`, contains finite values, and retains all approved
baseline keys.

- [ ] **Step 5: Commit the reconstruction path**

```bash
git add scripts/refresh_c2_figure_volumes.py tests/test_main_model_figure_refresh.py
git commit -m "feat: refresh figure volumes from C2 checkpoint"
```

### Task 3: Convert Geophysical Figures To Displacement And PGD

**Files:**
- Modify: `scripts/geophys_figures.py`
- Modify: `tests/test_main_model_figure_refresh.py`

- [ ] **Step 1: Add failing physical-label and peak-map tests**

Require `pgd_map` to return `max_t ||u||_2`, `tpgd_map` to return the saved
sample time of that maximum, and inspect the plotting source for the required
labels `displacement (mm)`, `PGD (mm)`, and `$T_{PGD}$ (s)`. Disallow the old
display strings `velocity (mm/s)`, `PGV (mm/s)`, and `$T_{PGV}$`.

- [ ] **Step 2: Run tests and verify they fail**

Expected: the old `pgv_map`/`tpgv_map` names and labels fail the assertions.

- [ ] **Step 3: Update computations, labels, output names, and cache default**

Rename peak helpers and their call sites:

```python
def pgd_map(vol):
    magnitude = np.sqrt((vol ** 2).sum(axis=-1))
    return magnitude.max(axis=0)


def tpgd_map(vol, dt):
    magnitude = np.sqrt((vol ** 2).sum(axis=-1))
    return magnitude.argmax(axis=0).astype(np.float64) * dt
```

Use `DISPLACEMENT_SCALE_TO_MM`, switch the default cache directory to the
dated C2 refresh directory, and rename generated files to `_pgd_`, `_tpgd_`,
and `stats_H_pgd_tpgd_scatter.png`. Preserve EM, PM, NCC, ACC, and RFNE
formulas because they operate on the same displacement histories.

- [ ] **Step 4: Run focused tests and render the one-event smoke figures**

Run the focused tests, then render S1.HNCZ without aggregate mode. Expected:
seismogram, PGD, flagship, and TPGD PNG files are created without traceback.

- [ ] **Step 5: Commit the geophysical plot refresh**

```bash
git add scripts/geophys_figures.py tests/test_main_model_figure_refresh.py
git commit -m "fix: express geophysical figures as displacement"
```

### Task 4: Refresh Spatial, Error-Spectrum, And Point-Trace Figures

**Files:**
- Modify: `scripts/plot_wavefield_horizontal_comparisons.py`
- Modify: `scripts/plot_vy_comparison_mapped_volume.py`
- Modify: `scripts/plot_wavelet_resshift_point_waveform.py`
- Modify: `scripts/plot_error_energy_spectrum.py`
- Modify: `tests/test_main_model_figure_refresh.py`

- [ ] **Step 1: Add failing source and label tests**

Require every script that loads a Wavelet-ResShift checkpoint to use
`MAIN_RUN_DIR`, require mapped-volume plotting to use the C2 refresh cache, and
disallow the display strings `Vy amplitude`, `Velocity`, `m/s`, and `mm/s`.

- [ ] **Step 2: Verify tests fail on the old defaults**

Run the focused pytest command. Expected: old run directories and velocity
labels are reported.

- [ ] **Step 3: Update current plotting code without redesigning its layout**

Keep existing panels, map layers, colour maps, percentiles, frame selection,
and model order. Change only the Wavelet-ResShift source and physical labels:

```python
WAVEFIELD_COLORBAR_TITLE = r"Normalized $u_y$ displacement ($u_y/u_{max}$)"
ERROR_COLORBAR_TITLE = r"Normalized absolute displacement error"
```

The point-trace metadata must report stored displacement in m and displayed
displacement/FFT amplitude in mm. The spatial error spectrum caption must
average over `$u_x,u_y,u_z$` rather than `$V_x,V_y,V_z$`.

- [ ] **Step 4: Run focused plotting tests**

Run:

```bash
/home/lz/miniconda3/envs/pytorch/bin/python -m pytest -q \
  tests/test_main_model_figure_refresh.py \
  tests/test_plot_wavefield_horizontal_comparisons.py \
  tests/test_plot_wavelet_resshift_point_waveform.py
```

Expected: all pass.

- [ ] **Step 5: Commit the non-geophysical plot updates**

```bash
git add scripts/plot_wavefield_horizontal_comparisons.py \
  scripts/plot_vy_comparison_mapped_volume.py \
  scripts/plot_wavelet_resshift_point_waveform.py \
  scripts/plot_error_energy_spectrum.py \
  tests/test_main_model_figure_refresh.py
git commit -m "fix: redraw result figures from C2 displacement outputs"
```

### Task 5: Reconstruct All Events And Render Every Figure

**Files:**
- Create outputs under: `results/metrics/geophysics_c2_displacement_20260908/`
- Create outputs under: `results/figures/c2_displacement_20260908/`

- [ ] **Step 1: Launch eight independent event shards**

Run one shard per GPU with `CUDA_VISIBLE_DEVICES=<gpu>` and `--num-shards 8
--shard-index <gpu>`. Each process writes only its assigned event files.
Expected: 23 unique validated event volumes and no overlapping output writes.

- [ ] **Step 2: Validate the complete cache set**

For all 23 volumes, call `assert_c2_cache`, verify the same frames and grids as
the source cache, and verify finite `[55,200,148,3]` C2 predictions.

- [ ] **Step 3: Render all geophysical figures once**

Run `scripts/geophys_figures.py` against the refresh cache with S1.HNCZ as the
representative event and aggregate mode enabled. Expected: displacement
traces, PGD/$T_{\mathrm{PGD}}$ maps and scatter, EM/PM, NCC-distance, and
summary outputs in the dated figure directory.

- [ ] **Step 4: Render the remaining result figures**

Run the existing mapped ten-model plot for S1.HNCZ frame 20, its shared-scale
absolute-error companion, the multi-frame Wavelet-ResShift montage, the point
trace/spectrum, and the spatial error-energy spectrum. Every command must use
the C2 run or the validated C2 refresh cache.

- [ ] **Step 5: Inspect representative PNG files**

Open at least the ten-model reconstruction, ten-model error map, seismograms,
flagship PGD figure, PGD map, and PGD/$T_{\mathrm{PGD}}$ scatter at original
resolution. Require unclipped labels, readable legends, shared comparison
scales, correct coastline/topography overlays, and visibly populated C2
panels.

### Task 6: Switch The Manuscript To Validated Assets

**Files:**
- Modify: `JGR_Diffusion_model/figures/code/*.tex` where result paths changed
- Modify: `JGR_Diffusion_model/sections/4_experiments.tex` only if a referenced filename changed
- Modify: `JGR_Diffusion_model/figures/source/` only for validated local copies

- [ ] **Step 1: Update figure paths and captions**

Point the active manuscript figures at the dated C2 displacement directory and
use `PGD`, `$T_{\mathrm{PGD}}$`, displacement response, and mm consistently.
Do not edit the manually retained `PGD_r=0.9383` or `TPGD-MAE=1.153 s` table
values.

- [ ] **Step 2: Scan source and regenerated-image metadata**

Run:

```bash
rg -n -i 'velocity|mm/s|PGV|TPGV' \
  JGR_Diffusion_model/sections JGR_Diffusion_model/tables \
  JGR_Diffusion_model/figures/code scripts
```

Expected: no legacy term describes this dataset or appears as a display label;
generic literature discussion and explicit legacy-term rejection tests may
remain.

- [ ] **Step 3: Compile the manuscript**

Run:

```bash
cd JGR_Diffusion_model
latexmk -g -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Expected: exit 0, all refreshed graphics resolve, and no undefined citations
or references are introduced.

- [ ] **Step 4: Review the final diff without staging generated results**

Check that code changes are scoped to checkpoint provenance and physical
terminology. Do not stage multi-gigabyte NPZ caches or generated PNG files in
the public code commit unless the user separately requests it.

