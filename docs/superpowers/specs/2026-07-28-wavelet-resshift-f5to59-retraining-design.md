# Wavelet-ResShift 5–59 Frame Clean Retraining Design

## Objective

Determine whether frames 60–79 are responsible for the late-time wavefield collapse without allowing those frames to leak through pretrained weights, validation selection, schedule selection, or test tuning.

The experiment keeps the real coarse-grid-to-fine-grid task and the causal pairing `LR(t-2) -> HR(t)`. It changes only the target-frame range from `[5, 80)` to `[5, 60)` and retrains the complete V3-to-V4 pipeline.

## Scientific Question

The experiment must distinguish two different conclusions:

1. **Intrinsically difficult late frames:** the existing V4 is already strong on frames 5–59, and removing frames 60–79 only raises the aggregate score because the hard samples are no longer evaluated.
2. **Negative transfer from late frames:** a clean model trained only on frames 5–59 improves over the existing V4 when both are evaluated on the same 5–59 test subset.

Only the second result supports the claim that excluding frames 60–79 improves learning on the retained time range.

## Data Protocol

- Frame interval: target HR frames 5–59 inclusive (`min_frame=5`, `max_frame_exclusive=60`).
- Pairing: `LR(t-2) -> HR(t)` with offset 2.
- Components: joint Vx, Vy, and Vz.
- Spatial grids: HR `200 x 148`, LR `50 x 37`.
- Split unit: seismic event, never individual frames.
- Split seed: 42.
- Event membership: exactly the same 109 train, 23 validation, and 23 test events as the existing `[5, 80)` dataset.
- Expected sample counts:
  - train: `109 x 55 = 5,995`;
  - validation: `23 x 55 = 1,265`;
  - test: `23 x 55 = 1,265`.
- The dataset builder must fail if event membership differs from the existing manifest.
- Existing datasets and outputs are immutable inputs and must not be overwritten.

## Training Protocol

### Stage 1: clean V3

- Initialize Wavelet-ResShift V3 from random weights.
- Do not load any checkpoint trained on frames 60–79.
- Preserve the existing optimizer, batch size, losses, patch size, and four-GPU DDP behavior.
- Train for 410 epochs. This approximately preserves total sample exposures relative to `8,175 x 300` in the old V3 run (`5,995 x 410`).
- Move the StepLR midpoint from epoch 150 to epoch 205.
- Select the best checkpoint using validation data only.

### Stage 2: clean PCWG-ResShift V4

- Initialize only from the new clean V3 best checkpoint.
- Initialize the V4-only modules with their existing zero-initialization policy.
- Optimize the entire model end to end; do not freeze the V3 backbone.
- Preserve the V4 optimizer, loss definitions, batch size, and four-GPU DDP behavior.
- Train for 220 epochs. This approximately preserves total sample exposures relative to `8,175 x 160` in the old V4 run (`5,995 x 220`).
- Move the StepLR midpoint from epoch 80 to epoch 110.
- Scale the V4 loss delay from 5 to 7 epochs and the warmup from 15 to 21 epochs so their sample-exposure durations remain approximately unchanged.
- Select the best checkpoint using validation data only.

This remains a two-stage fine-tuning method and must be labelled accordingly. It is clean with respect to the 60-frame cutoff, but it is not a V4-from-scratch architecture experiment.

## Inference Schedule

- Run the S0–S4 schedule gate after clean V3 training and before clean V4 training. Every candidate must initialize from the clean V3 checkpoint and use only the new 5–59 training and validation data.
- Include the existing S3 schedule (`steps=10`, `power=1.0`, `kappa=1.5`) as one frozen candidate.
- Train the clean V4 with the validation-selected schedule.
- Never use test metrics or test images for schedule selection.
- If the winner is not S3, also evaluate the final clean V4 checkpoint with S3 at inference time and report both results; the validation-selected result remains the primary result.

## Evaluation Protocol

Evaluate these models on the exact same 1,265 retained test samples:

1. existing V4 trained on frames 5–79;
2. clean V3 trained on frames 5–59;
3. clean V4 trained on frames 5–59.

For each model, report:

- physical-unit PSNR, RMSE, correlation, and standard-deviation ratio;
- low-, mid-, and high-frequency spectral error;
- DTCWT phase error, orientation error, ridge Chamfer distance, and fragmentation error;
- per-component and all-component aggregates;
- frame-regime aggregates for `[5, 30)` and `[30, 60)`;
- full-field, full-coverage evaluation rather than only the 83% non-overlapping validation crop.

Generate seismic-color visualizations for frames 5, 10, 20, 30, 40, 50, and 59 for Vx, Vy, and Vz. Each row must use the HR-derived symmetric color limit shared by LR, SR, and HR.

## Interpretation Rules

- Do not claim that the network improved merely because the 5–59 aggregate is higher than the old 5–79 aggregate; the sample set is easier.
- Claim negative-transfer reduction only if the clean V4 beats the existing V4 on the identical 5–59 test subset.
- Report frames 60–79 as an excluded out-of-scope regime, not as missing or failed samples.
- If the clean V4 does not improve on the common subset, retain the current model and conclude that the late-frame problem is intrinsic conditional mismatch rather than training contamination.
- If the 5–59 protocol becomes the paper's main protocol, all baselines must later be retrained on the same clean dataset and budget policy.

## Acceptance Criteria

The experiment is complete only when:

- the new manifest matches the old event membership and expected counts;
- neither training stage loads a checkpoint that saw frames 60–79;
- V3 and V4 finish their configured sample-exposure budgets without NaNs;
- validation-only schedule selection is recorded;
- all 1,265 held-out test samples are evaluated with full spatial coverage;
- common-subset comparisons and the specified multi-frame figures are produced;
- all artifacts use new output directories and the old runs remain unchanged.

## Non-Goals

- This experiment does not prove that V4 is superior when both V3 and V4 are trained from random initialization.
- It does not solve coarse/fine simulation divergence after frame 60.
- It does not rerun every baseline until the cutoff experiment establishes that frames 5–59 should become the paper protocol.
- It does not introduce temporal inputs, new attention blocks, or new loss terms.
