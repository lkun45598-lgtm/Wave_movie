# NZ Wavefield FNO Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train a standard FNO2d baseline for 300 epochs on four GPUs and report physical-space NZ wavefield reconstruction metrics comparable with the existing baselines.

**Architecture:** Reuse the repository's existing full-field FNO2d and generic OceanNPY trainer. Add only an experiment configuration and a standalone post-training evaluator; do not alter model, trainer, dataset, or existing baseline code.

**Tech Stack:** Python, PyTorch, torch.distributed/NCCL, YAML, NumPy, pytest.

---

### Task 1: Add the four-GPU FNO experiment configuration

**Files:**
- Create: `configs/nz_wavefield_fno2d_xyz_4x.yaml`
- Create: `run_nz_fno2d_xyz_4gpu.sh`

- [ ] **Step 1: Create the configuration**

Use the approved values: `FNO2d`, three input/output channels, modes
`[15, 12, 9, 9, 9]`, layers `[16, 24, 24, 32, 32]`, 4x upsampling,
full-image data, PGN normalization, `max_frame: 80`, per-rank batch size 4,
four-GPU DDP, 300 epochs, AdamW at `1e-3`, and the composite SR loss.

- [ ] **Step 2: Validate the YAML contract**

Run:

```bash
python - <<'PY'
import yaml
path = "configs/nz_wavefield_fno2d_xyz_4x.yaml"
with open(path) as stream:
    cfg = yaml.safe_load(stream)
assert cfg["model"]["name"] == "FNO2d"
assert cfg["model"]["in_dim"] == cfg["model"]["out_dim"] == 3
assert cfg["model"]["upsample_factor"] == [4, 4]
assert cfg["data"]["patch_size"] is None
assert cfg["data"]["max_frame"] == 80
assert cfg["data"]["train_batchsize"] == 4
assert cfg["train"]["distribute"] is True
assert cfg["train"]["distribute_mode"] == "DDP"
assert cfg["train"]["device_ids"] == [0, 1, 2, 3]
assert cfg["train"]["epochs"] == 300
print("CONFIG_CHECK=PASS")
PY
```

Expected: `CONFIG_CHECK=PASS`.

- [ ] **Step 3: Run the repository dataset validator**

Run:

```bash
python Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked/validate_dataset.py \
  --dataset_root /data/Wavefield-modeling/nz_wavefield_xyz_4x_full
```

Expected: JSON status `success`, variables `Vx`, `Vy`, `Vz`, HR shape
`200 x 148`, LR shape `50 x 37`, and no count mismatch.

- [ ] **Step 4: Add and validate the project-style launcher**

Mirror `run_nz_resshift_xyz_4gpu.sh`: use physical GPUs `3,4,5,7`, create a
timestamped output directory, copy the source config there, rewrite the copied
`log_dir` and `saving_path`, set the same NCCL variables, run four ranks through
`main_ddp.py`, and tee output to `training.log`.

Run:

```bash
bash -n run_nz_fno2d_xyz_4gpu.sh
```

Expected: exit code 0.

### Task 2: Verify model and distributed execution before the long run

**Files:**
- Temporarily create then remove: `configs/.nz_wavefield_fno2d_xyz_4x_smoke.yaml`

- [ ] **Step 1: Run the existing CPU output-shape preflight**

Run from the training package directory:

```bash
python check_output_shape.py \
  --config /data1/user/lz/wave_movie_new/configs/nz_wavefield_fno2d_xyz_4x.yaml \
  --device cpu
```

Expected: `__shape_check__` payload with status `ok`, LR
`[50, 37, 3]`, and an output covering HR `[200, 148, 3]`.

- [ ] **Step 2: Verify CUDA and four visible devices**

Run:

```bash
nvidia-smi --query-gpu=index,name,memory.total,memory.used \
  --format=csv,noheader
```

Expected: at least four usable GPUs.

- [ ] **Step 3: Create a temporary one-epoch smoke configuration**

Copy the production configuration and change only the output directory,
`epochs: 1`, `eval_freq: 1`, `saving_ckpt: false`, and `max_frame: 5`. The
OceanNPY loader does not implement `subset/subset_ratio`; `max_frame: 5`
retains 301 train, 82 validation, and 82 test samples and therefore gives each
DDP rank multiple real optimizer steps. The production configuration remains
unchanged at `max_frame: 80`.

- [ ] **Step 4: Run four-rank DDP smoke training**

Run from the training package directory:

```bash
CUDA_VISIBLE_DEVICES=3,4,5,7 torchrun --nproc_per_node=4 \
  main_ddp.py --config \
  /data1/user/lz/wave_movie_new/configs/.nz_wavefield_fno2d_xyz_4x_smoke.yaml
```

Expected: NCCL initializes four ranks, at least one optimizer step has finite
loss, epoch 1 completes, and a best checkpoint is loadable.

- [ ] **Step 5: Remove only the temporary smoke configuration**

Delete `configs/.nz_wavefield_fno2d_xyz_4x_smoke.yaml` after preserving the
smoke log under `outputs/nz_wavefield_fno2d_xyz_4x_smoke`.

### Task 3: Start and monitor the complete training run

**Files:**
- Generate: `outputs/nz_wavefield_fno2d_xyz_4x_YYYYMMDD_HHMMSS/config.yaml`
- Generate: `outputs/nz_wavefield_fno2d_xyz_4x_YYYYMMDD_HHMMSS/train.log`
- Generate: `outputs/nz_wavefield_fno2d_xyz_4x_YYYYMMDD_HHMMSS/training.log`
- Generate: `outputs/nz_wavefield_fno2d_xyz_4x_YYYYMMDD_HHMMSS/best_model.pth`
- Generate: `outputs/nz_wavefield_fno2d_xyz_4x_YYYYMMDD_HHMMSS/model_epoch_*.pth`
- Generate: `outputs/nz_wavefield_fno2d_xyz_4x_YYYYMMDD_HHMMSS/test_samples.npz`

- [ ] **Step 1: Confirm the output directory does not contain another run**

Run:

```bash
test -z "$(find outputs -maxdepth 2 -path \
  'outputs/nz_wavefield_fno2d_xyz_4x_*/best_model.pth' -print -quit)"
```

Expected: exit code 0. If it fails, stop instead of overwriting a checkpoint.

- [ ] **Step 2: Launch four-GPU production training**

Run from the project root through the project-style launcher:

```bash
bash run_nz_fno2d_xyz_4gpu.sh
```

- [ ] **Step 3: Verify early-run health**

Confirm the resolved config reports world size 4, the log reports finite loss,
all four ranks remain alive, and epoch progress advances. Record the number of
train batches per rank so optimizer updates can be reported accurately.

- [ ] **Step 4: Monitor until the terminal training event**

Expected: `training_end` reports 300 actual epochs and no `training_error`.
Do not claim completion while the process is still running.

- [ ] **Step 5: Verify required artifacts**

Run:

```bash
RUN_DIR=$(find outputs -maxdepth 1 -type d \
  -name 'nz_wavefield_fno2d_xyz_4x_*' | sort | tail -1)
test -s "$RUN_DIR/best_model.pth"
test -s "$RUN_DIR/test_samples.npz"
rg -n 'training_end|training_error' "$RUN_DIR/training.log"
```

Expected: non-empty checkpoint and samples; one `training_end` and no
`training_error`.

### Task 4: Add test-first physical-space evaluation

**Files:**
- Create: `tests/test_evaluate_nz_fno.py`
- Create: `tools/evaluate_nz_fno.py`
- Generate: `<timestamped-run>/physical_metrics.json`

- [ ] **Step 1: Write failing unit tests for metric accumulation**

Tests must cover exact prediction, scaled prediction, constant-array
correlation handling, channel-wise aggregation, and JSON-serializable output.
The public functions are `sample_metrics(pred, target)` and
`summarize_metrics(records, channel_names)`.

- [ ] **Step 2: Run tests and verify RED**

Run:

```bash
python -m pytest -q tests/test_evaluate_nz_fno.py
```

Expected: fail because `tools.evaluate_nz_fno` does not exist.

- [ ] **Step 3: Implement the standalone evaluator**

The evaluator loads the resolved run configuration and best checkpoint in
single-GPU inference mode, reconstructs the same uniformly selected test
filenames used by `evaluate_testset.py`, decodes predictions and targets to
physical space, and reports per-channel and aggregate PSNR, correlation, RMSE,
and `pred_std / hr_std`. It writes only
`<timestamped-run>/physical_metrics.json`.

- [ ] **Step 4: Run tests and verify GREEN**

Run:

```bash
python -m pytest -q tests/test_evaluate_nz_fno.py
```

Expected: all tests pass.

- [ ] **Step 5: Evaluate 500 held-out samples**

Run:

```bash
CUDA_VISIBLE_DEVICES=3 python tools/evaluate_nz_fno.py \
  --run "$RUN_DIR" --num-samples 500
```

Expected: `physical_metrics.json` identifies 500 samples and contains finite
metrics for `Vx`, `Vy`, and `Vz`.

### Task 5: Final verification and experiment handoff

**Files:**
- Verify: `configs/nz_wavefield_fno2d_xyz_4x.yaml`
- Verify: `<timestamped-run>/physical_metrics.json`

- [ ] **Step 1: Run source and configuration checks**

Run:

```bash
python -m py_compile tools/evaluate_nz_fno.py tests/test_evaluate_nz_fno.py
python -m pytest -q tests/test_evaluate_nz_fno.py
```

Expected: compilation succeeds and all tests pass.

- [ ] **Step 2: Audit the run provenance**

Confirm resolved config values, four-GPU world size, effective global batch
size 16, 300 epochs, best epoch, parameter count, elapsed time, batches per
rank, total optimizer updates, and checkpoint identity.

- [ ] **Step 3: Compare without overclaiming**

Report FNO alongside ResShift, EDSR, UNet2d, and SwinIR using the existing
500-sample physical-space table. Explicitly distinguish equal epochs from
unequal optimizer-update and compute budgets.
