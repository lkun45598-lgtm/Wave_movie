# Reproducibility Protocol

## Authoritative Configuration

- Config: `configs/nz_wavefield_wavelet_resshift_xyz_4x_v5_f5to59.yaml`
- Trainer registry: `WaveletResshift`
- Network: `models.resshift.models.unet.UNetModelSwinWavelet`
- Input/output: one `Vx/Vy/Vz` frame to one `Vx/Vy/Vz` frame
- Conditions: `x_norm`, `y_norm`, `t_norm`
- Haar bands: one approximation plus three detail bands per component
- Internal scale changes: DWT/IWT
- Diffusion steps: 15
- Epoch budget: 410
- Random seed: 42

The objective is subband-weighted wavelet MSE (`1.0, 1.5, 1.5, 1.35`),
wavelet relative-L2 (weight `0.1`), and physical-domain L1 (weight `1.0`).
Source-relative maps, wavefront attention, joint mixers, and structure losses are
not part of the final model.

## Environment

Use Python 3.10 or newer with a CUDA-compatible PyTorch installation, then run:

```bash
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Data

Prepare the event-level split described in `docs/DATASET.md`. All normalization
statistics must be derived from the training split. The expected full test set
contains 1,265 snapshots from 23 held-out events, with 55 saved frames per
event.

## Training

```bash
DATASET_ROOT=/absolute/path/to/nz_wavefield_event_split \
PHYS_GPUS=0,1 \
NPROC=2 \
bash scripts/train_wavelet_resshift_v5.sh
```

The launcher copies the portable configuration into a timestamped directory,
injects local data/output paths, starts DDP training, and evaluates the best
checkpoint. The batch size in the YAML is per DDP rank.

## Baselines

FNO, U-Net, and EDM use `scripts/run_legacy_baseline.sh`. EDSR, MWCNN, SwinIR,
HAT, and DRCT use `scripts/run_deep_baseline.sh`. Provide `DATASET_ROOT` as
shown above; runtime configurations are written beside their checkpoints.

## Final Ablations

```bash
python scripts/generate_final_ablation_configs.py
DRY_RUN=1 bash scripts/launch_final_ablation_6gpu_queue.sh
```

The generator emits six controlled configurations: full model, vanilla spatial
ResShift, no auxiliary maps, uniform subband MSE, no relative-L2, and no
physical-domain L1. The spatial ResShift comparison measures the complete
wavelet pipeline against vanilla ResShift; it does not isolate DWT/IWT as a
single variable.

## Evaluation

Use the script help output as the source of truth for run and output paths:

```bash
python scripts/evaluate_wdm_paper_metrics.py --help
python scripts/evaluate_ablation.py --help
python scripts/evaluate_ablation_physical.py --help
python scripts/evaluate_repeated_sampling.py --help
python scripts/benchmark_inference.py --help
```

Standard metrics are evaluated on decoded `200 x 148 x 3` fields. Eventwise
physical metrics reconstruct all 55 saved frames before calculating PGV,
sampled PGV time, waveform correlation, envelope/phase misfit, ACC, and RFNE.

Repeated stochastic samples characterize model spread conditional on the
available coarse state. Their empirical intervals are not confidence intervals
unless a separate calibration test demonstrates nominal coverage.

## Reporting Checklist

Record the checkpoint, Git commit, event-split manifest, GPU model, PyTorch and
CUDA versions, per-rank batch size, number of GPUs, inference seed, and any
configuration override. Changes to the event split, normalization statistics,
conditioning channels, loss weights, or diffusion schedule define a different
experiment.
