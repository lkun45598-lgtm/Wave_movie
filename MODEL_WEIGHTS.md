# Model Weights

Model checkpoints are not committed to Git history. The best Wavelet-ResShift checkpoint exceeds GitHub's regular 100 MB per-file limit, and the same external-weight policy is used for all learned baselines. Bicubic interpolation has no checkpoint.

## Backup Layout

The inference checkpoints are stored under human-readable model directories:

```text
/data1/user/lz/wavelet_resshift_backup_20260804/model_weights/
├── edm/best_model.pth
├── fno/best_model.pth
├── unet/best_model.pth
└── wavelet_resshift_v5/best_model.pth
```

| Model | Backup path relative to `wavelet_resshift_backup_20260804/` | Size (bytes) |
|---|---|---:|
| EDM | `model_weights/edm/best_model.pth` | 8,852,066 |
| FNO | `model_weights/fno/best_model.pth` | 14,581,154 |
| U-Net | `model_weights/unet/best_model.pth` | 1,964,706 |
| Wavelet-ResShift V5 | `model_weights/wavelet_resshift_v5/best_model.pth` | 204,679,712 |

The complete run directories are retained separately under `results/` in the backup. They contain the frozen runtime configurations, logs, generated samples, and resumable epoch checkpoints.

## Training Checkpoints

The Wavelet-ResShift run archive contains:

| File | Size (bytes) | Purpose |
|---|---:|---|
| `best_model.pth` | 204,679,712 | Inference and evaluation |
| `model_epoch_299.pth` | 612,055,104 | Resume training |
| `model_epoch_349.pth` | 612,055,104 | Resume training |
| `model_epoch_399.pth` | 612,055,104 | Resume training from the best epoch checkpoint |

The EDM, FNO, and U-Net run archives likewise retain their available epoch checkpoints. Use `best_model.pth` for figure reconstruction and evaluation.

The backup-wide integrity manifest is stored in `wavelet_resshift_backup_20260804/SHA256SUMS`. It is used only to verify file integrity; checkpoint paths and directory names are based on model names, not checksum values.

## Future Distribution

Recommended public distribution options are GitHub Release assets, an institutional data repository, or Git LFS. Preserve the model-based directory layout when publishing the weights so that plotting and evaluation commands remain easy to read.
