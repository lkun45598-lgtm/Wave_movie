# FNO Batch Size 32 Design

## Goal

Increase the NZ wavefield FNO2d training batch size from 4 to 32 samples per
DDP rank. With the existing four-rank launcher, the global training batch size
will increase from 16 to 128.

## Scope

- Change `data.train_batchsize` in
  `configs/nz_wavefield_fno2d_xyz_4x.yaml` from 4 to 32.
- Keep `data.eval_batchsize` at 4.
- Keep the AdamW learning rate at `1.0e-3` so batch size is the only training
  hyperparameter changed.
- Keep the existing four-GPU DDP launcher and all model settings unchanged.
- Do not restart the full training run automatically.

## Validation

1. Assert that the YAML parses and reports a training batch size of 32.
2. Run the repository's GPU memory estimator with the updated configuration on
   one idle RTX 4090.
3. Require the dry-run forward and backward pass to complete without CUDA OOM.
4. Confirm no `main_ddp.py` training process is running after validation.

## Operational Notes

The stopped run used batch size 4 and reached epoch 51. Its latest periodic
checkpoint is `model_epoch_49.pth`; this change does not modify or remove that
output. A later training launch will create a new timestamped output directory
through the existing launcher.
