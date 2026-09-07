# GitHub Clean Release Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Publish the latest reproducible Wavelet-ResShift code on `origin/final` without including the manuscript, data, checkpoints, or bulky generated artifacts.

**Architecture:** Preserve the existing repository layout and history. Tighten release exclusions, align the canonical documentation with the simplified final model, explicitly stage only supported source/configuration/evaluation/test files and compact result summaries, then verify and push one incremental release commit.

**Tech Stack:** Git, Python 3.10, PyTorch, PyYAML, pytest, Bash.

---

### Task 1: Enforce release hygiene

**Files:**
- Modify: `.gitignore`

- [x] Remove broad exceptions that allow arbitrary result `.npy`, `.npz`, and log files to become unignored.
- [x] Add root exclusions for `node_modules/`, `backups/`, `JGR_Diffusion_model/`, archives, local PDFs, screenshots, and generated experiment trees.
- [x] Remove previously tracked generated results from the release tree; keep only compact documentation summaries.
- [x] Run `git check-ignore -v` against representative excluded files and confirm each resolves to the intended rule.
- [x] Run `git status --short` and confirm excluded local artifacts are no longer candidates for the release.

### Task 2: Align the public documentation

**Files:**
- Modify: `README.md`
- Modify: `README_ZH.md`
- Modify: `docs/REPRODUCIBILITY.md`
- Modify: `MODEL_WEIGHTS.md`
- Add: `docs/FINAL_MODEL_METRICS_SUMMARY.md`

- [x] Describe the authoritative model as single-frame Haar-domain ResShift with internal DWT/IWT, `x/y/t` conditioning, subband weights `[1.0, 1.5, 1.5, 1.35]`, relative-L2 weight `0.1`, and physical L1 weight `1.0`.
- [x] Remove public-facing claims that the final model uses source-relative maps, wavefront attention, joint mixers, or structure losses.
- [x] Update the supported baseline and evaluation sections to match the released registry and scripts.
- [x] Ensure every example uses repository-relative paths or explicit user-supplied paths rather than `/data1/...` paths.
- [x] Keep obsolete research-framework notes that describe removed modules out of the public release.

### Task 3: Curate the latest source and experiment entry points

**Files:**
- Modify: `wavelet_resshift/datasets/OceanNPY.py`
- Modify: `wavelet_resshift/main_ddp.py`
- Modify: `wavelet_resshift/models/__init__.py`
- Add: `wavelet_resshift/models/sr_baselines.py`
- Modify: `wavelet_resshift/models/resshift/models/wavefront_v5.py`
- Modify: `wavelet_resshift/trainers/__init__.py`
- Modify: `wavelet_resshift/trainers/base.py`
- Modify: `wavelet_resshift/trainers/wavefront_losses.py`
- Modify: `wavelet_resshift/trainers/wavelet_resshift_v4.py`
- Add: `scripts/generate_final_ablation_configs.py`
- Add: `scripts/evaluate_ablation.py`
- Add: `scripts/evaluate_ablation_physical.py`
- Add: `scripts/evaluate_all_baselines.py`
- Add: `scripts/evaluate_modern_baseline.py`
- Add: `scripts/evaluate_modern_geophysics.py`
- Add: `scripts/evaluate_repeated_sampling.py`
- Add: `scripts/merge_repeated_sampling_members.py`
- Add: `scripts/benchmark_inference.py`
- Add: `scripts/summarize_training_efficiency.py`
- Add: `scripts/prepare_efficiency_wavelet_config.py`
- Add: `scripts/geophys_figures.py`
- Add: `scripts/plot_geophysics_analysis.py`
- Add: `scripts/plot_vy_comparison_mapped_cached.py`
- Add: `scripts/plot_vy_comparison_mapped_volume.py`
- Add: `scripts/plot_wavelet_resshift_point_waveform.py`
- Add: `scripts/run_ablation.sh`
- Add: `scripts/run_ablation_when_gpu_free.sh`
- Add: `scripts/run_deep_baseline.sh`
- Add: `scripts/run_legacy_baseline.sh`
- Add: `scripts/launch_deep_baselines.sh`
- Add: `scripts/launch_final_ablation_6gpu_queue.sh`
- Add: `scripts/launch_legacy_baselines.sh`
- Add: `scripts/launch_modern_sr_baselines.sh`
- Add: `configs/ablation/final_full.yaml`
- Add: `configs/ablation/final_vanilla_resshift.yaml`
- Add: `configs/ablation/final_no_aux.yaml`
- Add: `configs/ablation/final_uniform_mse.yaml`
- Add: `configs/ablation/final_no_relative_l2.yaml`
- Add: `configs/ablation/final_no_physical_l1.yaml`
- Modify: `configs/nz_wavefield_wavelet_resshift_xyz_4x_v5_f5to59.yaml`
- Add: `configs/baselines/edsr.yaml`
- Add: `configs/baselines/mwcnn.yaml`
- Add: `configs/baselines/swinir.yaml`
- Add: `configs/baselines/hat.yaml`
- Add: `configs/baselines/drct.yaml`
- Modify: `configs/nz_wavefield_edm_xyz_4x_f5to59.yaml`
- Modify: `configs/nz_wavefield_fno2d_xyz_4x_highmodes_f5to59.yaml`
- Modify: `configs/nz_wavefield_unet2d_xyz_4x_f5to59.yaml`

- [x] Inspect all selected source/configuration diffs and retain only supported behavior.
- [x] Confirm the final configuration has exactly three auxiliary channels and no legacy wavefront/source-geometry modules.
- [x] Confirm the vanilla ResShift configuration has only `Vx/Vy/Vz`, no Haar settings, and no auxiliary maps.
- [x] Check selected scripts and YAML for machine-local paths and credentials.

### Task 4: Publish regression tests and verify the release

**Files:**
- Add: `tests/test_all_baselines_eval.py`
- Add: `tests/test_final_ablation_configs.py`
- Add: `tests/test_final_ablation_eval_paths.py`
- Add: `tests/test_optional_wavefront_dependency.py`
- Add: `tests/test_sr_baselines.py`
- Add: `tests/test_temporal_fusion.py`
- Add: `tests/test_temporal_wdm_eval.py`
- Add: `tests/test_plot_wavefield_horizontal_comparisons.py`
- Add: `tests/test_plot_wavelet_resshift_point_waveform.py`
- Modify: `scripts/compute_nz_wavelet_stats.py`
- Modify: `scripts/evaluate_wdm_paper_metrics.py`
- Modify: `scripts/plot_wavefield_horizontal_comparisons.py`

- [x] Run `python -m pytest -q tests` in the documented environment and require zero failures.
- [x] Run `python -m compileall -q wavelet_resshift scripts` and require exit code zero.
- [x] Explicitly stage the selected release files; do not use `git add .`.
- [x] Check `git diff --cached --check` and inspect `git diff --cached --stat`.
- [x] Confirm no staged file is at least 100 MB and scan staged text for credential patterns and `/data1/` paths.

### Task 5: Commit and push

**Files:**
- Git metadata only

- [ ] Commit the verified staged release with a descriptive release message.
- [ ] Push the current `final` branch to `origin/final` without force.
- [ ] Run `git rev-parse HEAD` and `git ls-remote origin refs/heads/final`; require identical commit IDs.
- [ ] Report the commit ID, branch, pushed scope, test result, and intentionally excluded local content.
