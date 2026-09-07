# Model Weights

Model checkpoints are intentionally excluded from Git history. Wavelet-ResShift
training checkpoints exceed GitHub's regular 100 MB per-file limit, and the
same external-weight policy is used for all learned baselines. Bicubic has no
checkpoint.

For local evaluation, use one directory per trained run:

```text
outputs/
  ablation/
    c2_no_wavefront_20260808_074238/
      config.yaml
      best_model.pth
  baselines/
    edm/config.yaml
    edm/best_model.pth
    edsr/config.yaml
    edsr/best_model.pth
```

The authoritative local main-model checkpoint is
`outputs/ablation/c2_no_wavefront_20260808_074238/best_model.pth`. Its runtime
configuration must match `configs/ablation/c2_no_wavefront.yaml`. The path is
an identity record for local reproducibility; the checkpoint binary remains
excluded from Git.

Each run must keep the exact runtime `config.yaml` beside `best_model.pth`.
Record a SHA-256 digest for every externally distributed checkpoint. Suitable
public distribution locations include a GitHub Release asset when size permits,
an institutional data repository, or an object store with a stable DOI/URL.

Do not commit optimizer states, epoch checkpoints, cached predictions, or local
filesystem paths. The repository's `.gitignore` blocks common weight and output
formats by default.
