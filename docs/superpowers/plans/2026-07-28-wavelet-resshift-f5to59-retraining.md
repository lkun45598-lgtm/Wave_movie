# Wavelet-ResShift 5–59 Clean Retraining Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run a leakage-free frames 5–59 V3-to-V4 retraining experiment, then compare it against the existing V4 on the identical retained test subset.

**Architecture:** A protocol validator freezes event membership and frame counts; a config resolver derives run-local V3/V4 YAML files from the existing checked-in configs; a single four-GPU launcher orchestrates dataset creation, clean V3 training, validation-only schedule selection, clean V4 training, common-subset evaluation, and visualization. The existing evaluator gains filename-based frame filtering and regime summaries so the old model keeps its original normalization while being evaluated only on frames 5–59.

**Tech Stack:** Bash, Python 3, PyTorch/DDP, PyYAML, NumPy, pytest, existing OceanNPY/ResShift training framework.

---

## File Map

- Create `tools/validate_nz_frame_cutoff_dataset.py`: validate frame bounds, counts, split membership, filenames, and offset metadata against the existing manifest.
- Create `tools/prepare_nz_frame_cutoff_configs.py`: generate run-local clean V3 and provisional V4 configs without modifying the existing YAML files.
- Modify `tools/evaluate_nz_wavelet_resshift.py`: filter samples by target frame and emit `[5,30)` / `[30,60)` summaries while preserving the model's original normalizer.
- Modify `tools/generate_pcwg_schedule_configs.py`: allow the clean launcher to choose the schedule-gate epoch budget explicitly.
- Create `run_nz_wavelet_resshift_f5to59_clean_4gpu.sh`: orchestrate all clean-data stages with resumable output paths and no old checkpoint loading.
- Create `tests/test_nz_f5to59_clean_retraining.py`: unit and protocol tests for the new helpers, evaluator filtering, and launcher invariants.

### Task 1: Freeze the 5–59 Dataset Protocol

**Files:**
- Create: `tools/validate_nz_frame_cutoff_dataset.py`
- Create: `tests/test_nz_f5to59_clean_retraining.py`

- [ ] **Step 1: Write failing manifest-validation tests**

Add tests using temporary reference/candidate manifests. The passing case must assert identical event lists and the counts `5995/1265/1265`; failure cases must cover a frame-60 sample, changed event membership, and wrong offset.

```python
def test_validate_cutoff_manifest_accepts_exact_f5to59_protocol(tmp_path):
    reference = make_manifest(frame_max=79, counts=(8175, 1725, 1725))
    candidate = make_manifest(frame_max=59, counts=(5995, 1265, 1265))
    validate_manifest(candidate, reference, min_frame=5, max_frame_exclusive=60)


def test_validate_cutoff_manifest_rejects_changed_event_membership(tmp_path):
    reference = make_manifest(frame_max=79, counts=(8175, 1725, 1725))
    candidate = make_manifest(frame_max=59, counts=(5995, 1265, 1265))
    candidate["splits"]["test"]["events"][0] = "S1.LEAK"
    with pytest.raises(ValueError, match="event membership"):
        validate_manifest(candidate, reference, min_frame=5, max_frame_exclusive=60)
```

- [ ] **Step 2: Run the focused test and confirm failure**

Run:

```bash
pytest -q tests/test_nz_f5to59_clean_retraining.py -k manifest
```

Expected: import failure because `validate_nz_frame_cutoff_dataset` does not exist.

- [ ] **Step 3: Implement strict manifest validation**

Implement a reusable function and CLI. Counts must be derived from `event_count * (max_frame_exclusive - min_frame)`, not silently accepted from caller input.

```python
def validate_manifest(candidate, reference, min_frame=5, max_frame_exclusive=60):
    expected_frames = max_frame_exclusive - min_frame
    if candidate["time_pairing"]["offset"] != 2:
        raise ValueError("time pairing offset must be 2")
    if candidate["frame_min_inclusive"] != min_frame:
        raise ValueError("candidate minimum frame mismatch")
    if candidate["frame_max_exclusive"] != max_frame_exclusive:
        raise ValueError("candidate maximum frame mismatch")
    for split in ("train", "valid", "test"):
        got = candidate["splits"][split]
        ref = reference["splits"][split]
        if got["events"] != ref["events"]:
            raise ValueError(f"{split} event membership differs from reference")
        expected_count = got["event_count"] * expected_frames
        if got["sample_count"] != expected_count:
            raise ValueError(f"{split} sample count mismatch")
        if got["frame_min"] != min_frame or got["frame_max"] != max_frame_exclusive - 1:
            raise ValueError(f"{split} frame range mismatch")
```

The CLI must also scan every component directory and reject filenames outside `[5,60)`.

- [ ] **Step 4: Run manifest tests**

Run:

```bash
pytest -q tests/test_nz_f5to59_clean_retraining.py -k manifest
```

Expected: all manifest tests pass.

- [ ] **Step 5: Commit the protocol validator**

```bash
git add wave_movie_new/tools/validate_nz_frame_cutoff_dataset.py wave_movie_new/tests/test_nz_f5to59_clean_retraining.py
git commit -m "feat: validate clean f5to59 dataset protocol"
```

### Task 2: Generate Leakage-Free Run Configs

**Files:**
- Create: `tools/prepare_nz_frame_cutoff_configs.py`
- Modify: `tests/test_nz_f5to59_clean_retraining.py`

- [ ] **Step 1: Write failing config-resolution tests**

```python
def test_prepare_v3_config_uses_clean_budget_and_random_initialization(tmp_path):
    config = prepare_v3_config(load_yaml(V3_BASE), CLEAN_DATASET, tmp_path / "v3")
    assert config["data"]["max_frame"] == 60
    assert config["train"]["epochs"] == 410
    assert config["schedule"]["step_size"] == 205
    assert config["train"]["load_ckpt"] is False
    assert config["train"]["ckpt_path"] == ""
    assert config["wavelet"]["stats_ready"] is False


def test_prepare_v4_config_uses_only_clean_v3_and_budget(tmp_path):
    stats = {"mean": [0.0] * 12, "std": [1.0] * 12}
    config = prepare_v4_config(
        load_yaml(V4_BASE), CLEAN_DATASET, tmp_path / "clean_v3.pth", stats, tmp_path / "v4"
    )
    assert config["wavefront_v4"]["pretrained_v3_path"] == str(tmp_path / "clean_v3.pth")
    assert "f5to79" not in config["wavefront_v4"]["pretrained_v3_path"]
    assert config["train"]["epochs"] == 220
    assert config["schedule"]["step_size"] == 110
    assert config["wavefront_v4"]["loss_delay_epochs"] == 7
    assert config["wavefront_v4"]["loss_warmup_epochs"] == 21
    assert config["evaluation"]["expected_test_samples"] == 1265
```

- [ ] **Step 2: Run the config tests and confirm failure**

Run:

```bash
pytest -q tests/test_nz_f5to59_clean_retraining.py -k prepare
```

Expected: import failure because the config resolver does not exist.

- [ ] **Step 3: Implement the config resolver and CLI**

Provide `v3` and `v4` subcommands. The V4 resolver must load the exact V3 `wavelet_stats.json` and copy its 12 means/stds into the V4 YAML.

```python
def prepare_v3_config(base, dataset_root, run_dir):
    config = copy.deepcopy(base)
    config["data"]["dataset_root"] = str(Path(dataset_root).resolve())
    config["data"]["max_frame"] = 60
    config["train"].update({"epochs": 410, "load_ckpt": False, "ckpt_path": ""})
    config["schedule"]["step_size"] = 205
    config["wavelet"].update({"stats_ready": False, "mean": [], "std": []})
    set_run_paths(config, run_dir, "nz_wavefield_wavelet_resshift_xyz_4x_v3_f5to59_clean")
    return config


def prepare_v4_config(base, dataset_root, clean_v3_checkpoint, stats, run_dir):
    config = copy.deepcopy(base)
    config["data"]["dataset_root"] = str(Path(dataset_root).resolve())
    config["data"]["max_frame"] = 60
    config["evaluation"]["expected_test_samples"] = 1265
    config["train"]["epochs"] = 220
    config["schedule"]["step_size"] = 110
    config["wavefront_v4"].update({
        "pretrained_v3_path": str(Path(clean_v3_checkpoint).resolve()),
        "loss_delay_epochs": 7,
        "loss_warmup_epochs": 21,
    })
    config["wavelet"].update({"stats_ready": True, "mean": stats["mean"], "std": stats["std"]})
    set_run_paths(config, run_dir, "nz_wavefield_pcwg_resshift_xyz_4x_v4_f5to59_clean")
    return config
```

- [ ] **Step 4: Run config tests**

Run:

```bash
pytest -q tests/test_nz_f5to59_clean_retraining.py -k prepare
```

Expected: all config tests pass.

- [ ] **Step 5: Commit the config resolver**

```bash
git add wave_movie_new/tools/prepare_nz_frame_cutoff_configs.py wave_movie_new/tests/test_nz_f5to59_clean_retraining.py
git commit -m "feat: resolve clean f5to59 training configs"
```

### Task 3: Add Common-Subset and Regime Evaluation

**Files:**
- Modify: `tools/evaluate_nz_wavelet_resshift.py`
- Modify: `tests/test_nz_f5to59_clean_retraining.py`

- [ ] **Step 1: Write failing filename-filter tests**

```python
def test_select_indices_filters_target_frames_and_preserves_order():
    names = ["S1.A_000005", "S1.A_000059", "S1.A_000060", "S1.B_000079"]
    assert select_sample_indices(names, 5, 60, None) == [0, 1]


def test_summarize_by_regime_uses_declared_half_open_ranges():
    names = ["S1.A_000005", "S1.A_000029", "S1.A_000030", "S1.A_000059"]
    grouped = group_record_indices(names, [("early", 5, 30), ("mid", 30, 60)])
    assert grouped == {"early": [0, 1], "mid": [2, 3]}
```

- [ ] **Step 2: Run the evaluator tests and confirm failure**

Run:

```bash
pytest -q tests/test_nz_f5to59_clean_retraining.py -k 'select_indices or regime'
```

Expected: missing helper function failures.

- [ ] **Step 3: Implement frame parsing, filtering, and regime summaries**

Add CLI flags `--frame-min`, `--frame-max-exclusive`, repeatable `--frame-regime NAME:START:END`, and optional `--override-steps`, `--override-power`, and `--override-kappa`. Filter before optional linspace subsampling so `--num-samples 1265` selects all retained samples. Apply schedule overrides to the loaded config before constructing the trainer; this permits the required S3 inference ablation without rewriting the run's frozen config.

```python
def target_frame(filename):
    match = re.search(r"_(\d+)$", Path(filename).stem)
    if match is None:
        raise ValueError(f"Cannot parse target frame from {filename}")
    return int(match.group(1))


def select_sample_indices(filenames, frame_min=None, frame_max_exclusive=None, limit=None):
    indices = [
        index for index, name in enumerate(filenames)
        if (frame_min is None or target_frame(name) >= frame_min)
        and (frame_max_exclusive is None or target_frame(name) < frame_max_exclusive)
    ]
    if limit is not None and limit < len(indices):
        positions = np.linspace(0, len(indices) - 1, limit).astype(int)
        indices = [indices[position] for position in positions]
    return indices
```

Store `frame_filter`, `frame_regimes`, and `metrics_by_frame_regime` in the output JSON. Regime summaries must reuse the existing `summarize()` function.

```python
def apply_schedule_override(args, steps=None, power=None, kappa=None):
    params = args["resshift"]["diffusion"]["params"]
    if steps is not None:
        params["steps"] = int(steps)
    if power is not None:
        params.setdefault("schedule_kwargs", {})["power"] = float(power)
    if kappa is not None:
        params["kappa"] = float(kappa)
    return args
```

- [ ] **Step 4: Run evaluator tests**

Run:

```bash
pytest -q tests/test_nz_f5to59_clean_retraining.py -k 'select_indices or regime'
```

Expected: all evaluator tests pass.

- [ ] **Step 5: Commit common-subset evaluation**

```bash
git add wave_movie_new/tools/evaluate_nz_wavelet_resshift.py wave_movie_new/tests/test_nz_f5to59_clean_retraining.py
git commit -m "feat: evaluate ResShift frame subsets and regimes"
```

### Task 4: Make Schedule-Gate Budget Explicit

**Files:**
- Modify: `tools/generate_pcwg_schedule_configs.py`
- Modify: `tests/test_nz_f5to59_clean_retraining.py`

- [ ] **Step 1: Write a failing candidate-budget test**

```python
def test_generate_candidates_accepts_explicit_epoch_budget(tmp_path):
    generated = generate_candidates(V4_BASE, tmp_path, candidate_epochs=41)
    for path in generated.values():
        assert load_yaml(path)["train"]["epochs"] == 41
```

- [ ] **Step 2: Run the test and confirm signature failure**

Run:

```bash
pytest -q tests/test_nz_f5to59_clean_retraining.py -k candidate_budget
```

Expected: `generate_candidates()` rejects the `candidate_epochs` keyword.

- [ ] **Step 3: Add the explicit epoch option**

```python
def generate_candidates(base_config, output_dir, candidate_epochs=30):
    if candidate_epochs < 1:
        raise ValueError("candidate_epochs must be positive")
    base = _load_yaml(base_config)
    if base.get("pcwg_schedule", {}).get("status") != "provisional":
        raise ValueError("Schedule candidates must be generated from a provisional V4 config")
    output_dir = Path(output_dir).resolve()
    generated = {}
    for name, params in CANDIDATES.items():
        candidate = apply_schedule(base, name, params)
        candidate["pcwg_schedule"]["status"] = "validation_candidate"
        candidate["pcwg_schedule"]["validation_only"] = True
        candidate["train"]["epochs"] = int(candidate_epochs)
        candidate_dir = output_dir / name
        config_path = candidate_dir / "config.yaml"
        _write_yaml(candidate, config_path)
        generated[name] = str(config_path)
    return generated
```

Add `--candidate-epochs` to the `generate` subcommand and pass it through `main()`.

- [ ] **Step 4: Run schedule and existing V4 tests**

Run:

```bash
pytest -q tests/test_nz_f5to59_clean_retraining.py tests/test_nz_wavelet_resshift_v4_config.py
```

Expected: all tests pass.

- [ ] **Step 5: Commit schedule configurability**

```bash
git add wave_movie_new/tools/generate_pcwg_schedule_configs.py wave_movie_new/tests/test_nz_f5to59_clean_retraining.py
git commit -m "feat: parameterize PCWG schedule gate budget"
```

### Task 5: Add the Resumable Four-GPU Clean Pipeline

**Files:**
- Create: `run_nz_wavelet_resshift_f5to59_clean_4gpu.sh`
- Modify: `tests/test_nz_f5to59_clean_retraining.py`

- [ ] **Step 1: Write failing launcher-invariant tests**

The test must assert all of these literal guards exist: physical GPUs default to `0,1,2,3`; dataset bounds are 5 and 60; expected counts are 5995/1265/1265; V3 config is generated with no checkpoint; V4 points to the just-produced V3 checkpoint; schedule candidates use validation only; the old V4 common subset uses `--frame-max-exclusive 60`; and visualization frames end at 59.

```python
def test_clean_launcher_locks_protocol_and_prevents_old_checkpoint_leakage():
    launcher = CLEAN_LAUNCHER.read_text()
    assert 'PHYS_GPUS="${PHYS_GPUS:-0,1,2,3}"' in launcher
    assert "--min-frame 5" in launcher
    assert "--max-frame-exclusive 60" in launcher
    assert "--candidate-epochs 41" in launcher
    assert "--frame-max-exclusive 60" in launcher
    assert "--frames 5,10,20,30,40,50,59" in launcher
    assert "f5to79_20260727_040452/best_model.pth" not in launcher
```

- [ ] **Step 2: Run launcher test and confirm failure**

Run:

```bash
pytest -q tests/test_nz_f5to59_clean_retraining.py -k launcher
```

Expected: launcher file does not exist.

- [ ] **Step 3: Implement stage markers and dataset creation**

Use a timestamped experiment root and fixed stage directories. Each stage writes `.complete` only after all required artifacts exist; rerunning with `EXPERIMENT_DIR=/absolute/path` resumes completed stages.

```bash
PHYS_GPUS="${PHYS_GPUS:-0,1,2,3}"
NPROC="${NPROC:-4}"
EXPERIMENT_DIR="${EXPERIMENT_DIR:-${PROJECT_ROOT}/outputs/nz_f5to59_clean_$(date +%Y%m%d_%H%M%S)}"
DATASET="${PROJECT_ROOT}/outputs/datasets/nz_wavefield_xyz_4x_eventsplit_aligned_offset2_f5to59_seed42"
V3_DIR="${EXPERIMENT_DIR}/v3"
GATE_DIR="${EXPERIMENT_DIR}/schedule_gate"
V4_DIR="${EXPERIMENT_DIR}/v4"
```

Build with the existing builder using `--reuse-hr-root` for the old HR arrays, then run the new validator before any training.

```bash
run_ddp() {
  local config_path="$1"
  local log_path="$2"
  cd "${TRAINING_DIR}"
  torchrun --nproc_per_node="${NPROC}" main_ddp.py --config "${config_path}" 2>&1 | tee "${log_path}"
  cd "${PROJECT_ROOT}"
}

run_gate_candidate() {
  local candidate="$1"
  local candidate_dir="${GATE_DIR}/${candidate}"
  cd "${TRAINING_DIR}"
  torchrun --nproc_per_node="${NPROC}" "${PROJECT_ROOT}/tools/generate_pcwg_schedule_configs.py" \
    train-validation-only --config "${candidate_dir}/config.yaml" --output-dir "${candidate_dir}" \
    2>&1 | tee "${candidate_dir}/training_validation_only.log"
  cd "${PROJECT_ROOT}"
}

evaluate_run() {
  local run_dir="$1"
  local output_path="$2"
  python "${PROJECT_ROOT}/tools/evaluate_nz_wavelet_resshift.py" \
    --run "${run_dir}" --checkpoint best_model.pth --num-samples 1265 \
    --frame-min 5 --frame-max-exclusive 60 \
    --frame-regime early:5:30 --frame-regime mid:30:60 \
    --structure-metrics --output "${output_path}"
}

python "${PROJECT_ROOT}/tools/build_wavefield_modeling_dataset.py" \
  --output-root "${DATASET}" --components X Y Z --offset 2 --target-frame-filenames \
  --min-frame 5 --max-frame-exclusive 60 --seed 42 --split-by-source \
  --reuse-hr-root "${REFERENCE_DATASET}" --workers 8
python "${PROJECT_ROOT}/tools/validate_nz_frame_cutoff_dataset.py" \
  --candidate "${DATASET}" --reference "${REFERENCE_DATASET}" \
  --min-frame 5 --max-frame-exclusive 60
```

- [ ] **Step 4: Implement V3, gate, and V4 stages**

V3 must run config preparation, train-only wavelet statistics, and four-card `torchrun`. The gate must generate five 41-epoch candidates and never call test evaluation. V4 must apply the selected schedule and load only `${V3_DIR}/best_model.pth`.

```bash
python "${PROJECT_ROOT}/tools/prepare_nz_frame_cutoff_configs.py" v3 \
  --base "${PROJECT_ROOT}/configs/nz_wavefield_wavelet_resshift_xyz_4x_v3.yaml" \
  --dataset "${DATASET}" --run-dir "${V3_DIR}" --output "${V3_DIR}/config.yaml"
python "${PROJECT_ROOT}/tools/compute_nz_wavelet_stats.py" \
  --config "${V3_DIR}/config.yaml" --output "${V3_DIR}/wavelet_stats.json"
run_ddp "${V3_DIR}/config.yaml" "${V3_DIR}/training.log"

python "${PROJECT_ROOT}/tools/prepare_nz_frame_cutoff_configs.py" v4 \
  --base "${PROJECT_ROOT}/configs/nz_wavefield_wavelet_resshift_xyz_4x_v4.yaml" \
  --dataset "${DATASET}" --run-dir "${V4_DIR}" \
  --v3-checkpoint "${V3_DIR}/best_model.pth" --wavelet-stats "${V3_DIR}/wavelet_stats.json" \
  --output "${EXPERIMENT_DIR}/v4_provisional.yaml"
python "${PROJECT_ROOT}/tools/generate_pcwg_schedule_configs.py" generate \
  --base-config "${EXPERIMENT_DIR}/v4_provisional.yaml" --output-dir "${GATE_DIR}" \
  --candidate-epochs 41
for candidate in S0 S1 S2 S3 S4; do
  run_gate_candidate "${candidate}"
done
python "${PROJECT_ROOT}/tools/generate_pcwg_schedule_configs.py" select \
  --gate-dir "${GATE_DIR}" --output "${GATE_DIR}/schedule_selection.json"
python "${PROJECT_ROOT}/tools/generate_pcwg_schedule_configs.py" apply-selection \
  --base-config "${EXPERIMENT_DIR}/v4_provisional.yaml" \
  --selection "${GATE_DIR}/schedule_selection.json" --output "${V4_DIR}/config.yaml"
run_ddp "${V4_DIR}/config.yaml" "${V4_DIR}/training.log"
```

- [ ] **Step 5: Implement common-subset evaluation and visualization**

Evaluate new V3 and V4 on 1,265 samples with the two frame regimes. Evaluate the existing V4 checkpoint using its original run/config plus the evaluator's frame filter. Generate Vx/Vy/Vz figures for frames `5,10,20,30,40,50,59`.

```bash
evaluate_run "${V3_DIR}" "${V3_DIR}/physical_metrics_test_f5to59.json"
evaluate_run "${V4_DIR}" "${V4_DIR}/physical_metrics_test_f5to59.json"
evaluate_run "${OLD_V4_DIR}" "${EXPERIMENT_DIR}/existing_v4_common_f5to59.json"
python "${PROJECT_ROOT}/tools/viz_nz_wavelet_resshift_multiframe.py" \
  --run "${V4_DIR}" --checkpoint best_model.pth --case S1.HNCZ \
  --frames 5,10,20,30,40,50,59 --device 0 --output-dir "${V4_DIR}/plots"
```

If `schedule_selection.json` does not select S3, call the evaluator once more for V4 with `--override-steps 10 --override-power 1.0 --override-kappa 1.5` and save `physical_metrics_test_f5to59_s3_ablation.json`.

- [ ] **Step 6: Run static launcher and protocol tests**

Run:

```bash
bash -n run_nz_wavelet_resshift_f5to59_clean_4gpu.sh
pytest -q tests/test_nz_f5to59_clean_retraining.py tests/test_nz_wavelet_resshift_v4_config.py
```

Expected: shell syntax succeeds and all tests pass.

- [ ] **Step 7: Commit the clean pipeline**

```bash
git add wave_movie_new/run_nz_wavelet_resshift_f5to59_clean_4gpu.sh wave_movie_new/tests/test_nz_f5to59_clean_retraining.py
git commit -m "feat: orchestrate clean f5to59 ResShift retraining"
```

### Task 6: Build and Verify the Clean Dataset

**Files:**
- Create at runtime: `outputs/datasets/nz_wavefield_xyz_4x_eventsplit_aligned_offset2_f5to59_seed42/**`

- [ ] **Step 1: Run only the data stage**

Run:

```bash
STOP_AFTER_STAGE=dataset PHYS_GPUS=0,1,2,3 ./run_nz_wavelet_resshift_f5to59_clean_4gpu.sh
```

Expected: the manifest reports 5,995/1,265/1,265 samples and exactly the reference event lists.

- [ ] **Step 2: Re-run validation independently**

Run:

```bash
python tools/validate_nz_frame_cutoff_dataset.py \
  --candidate outputs/datasets/nz_wavefield_xyz_4x_eventsplit_aligned_offset2_f5to59_seed42 \
  --reference outputs/datasets/nz_wavefield_xyz_4x_eventsplit_aligned_offset2_f5to79_seed42 \
  --min-frame 5 --max-frame-exclusive 60
```

Expected: `protocol valid` with the three expected counts and no frame 60–79 filenames.

### Task 7: Run and Monitor the Full Experiment

**Files:**
- Create at runtime: `outputs/nz_f5to59_clean_<timestamp>/**`

- [ ] **Step 1: Launch the four-GPU pipeline**

Run:

```bash
PHYS_GPUS=0,1,2,3 ./run_nz_wavelet_resshift_f5to59_clean_4gpu.sh
```

Expected stages: V3 410 epochs, S0–S4 validation gate, V4 220 epochs, three full evaluations, and seven-frame visualization.

- [ ] **Step 2: Monitor V3 and reject invalid training**

Confirm no NaN/Inf, the best checkpoint exists, and `wavelet_stats.json` reports 5,995 train samples. Do not proceed to the gate if any condition fails.

- [ ] **Step 3: Verify validation-only schedule selection**

Confirm all five candidate JSON files contain `"test_evaluated": false` and the selection JSON contains `"selection_scope": "validation_only"`.

- [ ] **Step 4: Monitor V4 and full evaluation**

Confirm no NaN/Inf, the V4 config references only the clean V3 checkpoint, and each evaluation contains 1,265 selected samples with both frame regimes.

- [ ] **Step 5: Compare the common subset**

Report existing V4 versus clean V3 versus clean V4 on identical frames 5–59. Attribute improvement to removing negative transfer only if clean V4 beats existing V4 on that common subset.

### Task 8: Final Verification

**Files:**
- Verify all code, configs, logs, JSON metrics, and plots produced above.

- [ ] **Step 1: Run the complete relevant test suite**

Run:

```bash
pytest -q tests/test_nz_f5to59_clean_retraining.py tests/test_nz_wavelet_resshift_v4_config.py tests/test_wavefront_v4.py tests/test_wavefront_structure_metrics.py
```

Expected: all available CPU tests pass; CUDA-only tests may skip when CUDA is unavailable.

- [ ] **Step 2: Verify no old artifacts changed**

Run:

```bash
git status --short
```

Expected: only intended source changes and user-owned pre-existing changes are present; old output directories remain untouched.

- [ ] **Step 3: Record the experimental conclusion**

Summarize common-subset numerical changes, per-regime behavior, amplitude ratio, spectral errors, structure metrics, and visual late-retained frame quality. Explicitly state whether the result supports negative transfer or only confirms that frames 60–79 are intrinsically harder.
