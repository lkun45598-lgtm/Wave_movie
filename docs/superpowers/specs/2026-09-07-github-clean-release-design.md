# GitHub Clean Release Design

## Objective

Publish a clean, reproducible snapshot of the latest Wavelet-ResShift code to
`https://github.com/lkun45598-lgtm/Wave_movie` on the existing `final` branch,
without publishing local datasets, checkpoints, bulky generated artifacts, or
the draft manuscript.

## Release Content

The release will contain:

- the current single-frame Wavelet-ResShift implementation;
- the final `x/y/t` conditioning path;
- the final training objective: subband-weighted wavelet MSE, wavelet
  relative-L2, and physical-domain L1;
- supported baseline implementations and portable configurations;
- current training, inference, standard-metric, geophysical-metric,
  efficiency, repeated-sampling, and final-ablation entry points;
- tests that cover the released paths;
- English and Chinese usage and reproducibility documentation;
- small, curated JSON, CSV, YAML, Markdown, and figure artifacts when they are
  necessary to document the reported results.

The release will not contain:

- `JGR_Diffusion_model/` or other manuscript sources;
- datasets or machine-local absolute data paths;
- `outputs/`, model checkpoints, optimizer states, or cached predictions;
- large `.npy` and `.npz` evaluation arrays;
- `node_modules/`, backups, archives, unrelated PDFs, screenshots, temporary
  logs, caches, or superseded one-off outputs;
- credentials, tokens, private keys, or environment files.

No excluded local file will be deleted. Exclusion applies only to Git tracking
and the release commit.

## Repository Organization

The existing top-level layout will be retained to avoid unnecessary refactors:

- `wavelet_resshift/`: reusable datasets, models, trainers, evaluation, and
  utilities;
- `configs/`: portable final-model, baseline, and paper-facing ablation
  configurations;
- `scripts/`: supported launch, inference, evaluation, and plotting entry
  points;
- `tests/`: regression and entry-point tests for released functionality;
- `docs/`: dataset, metrics, reproducibility, and final-model documentation;
- `results/`: only compact curated summaries and selected publication figures.

Obsolete experiment configurations may remain locally but will not be added to
the release. Existing tracked files will only be changed when needed for the
latest supported workflow or documentation.

## Documentation Contract

`README.md` and `README_ZH.md` will identify the authoritative final model and
describe it consistently as:

> ResShift with one-level Haar-domain representation, internal DWT/IWT
> multiscale processing, normalized spatial and physical-time (`x/y/t`)
> conditioning, subband-weighted wavelet MSE, wavelet relative-L2, and
> physical-domain L1.

The documentation will distinguish single-frame physical-time conditioning
from multiframe temporal modeling. Commands will use portable placeholders or
environment variables instead of local absolute paths.

## Git Strategy

Work will continue on the existing `final` branch, whose `origin` already
points to the requested repository. Files will be staged explicitly rather
than with a broad `git add .`. The release will be a normal incremental commit;
existing history will not be rewritten or force-pushed.

## Verification

Before the release commit and push:

1. Review the complete staged diff and staged file list.
2. Confirm that no staged file exceeds GitHub's 100 MB file limit.
3. Scan staged text for common credential patterns and machine-local paths.
4. Run the relevant test suite in the `pytorch` Conda environment.
5. Run Python syntax compilation for released Python entry points.
6. Check that documented configuration and registry names resolve.
7. Confirm the commit exists locally and that `origin/final` advances to that
   exact commit after pushing.

## Rollback and Risks

The current commit is the rollback point. Because the release uses a normal
incremental commit, it can be reverted without rewriting history. The main
risks are accidental inclusion of generated data, publishing stale experiment
paths, and documenting a model configuration that differs from the code.
Explicit staging, size and secret scans, tests, and a final staged-diff review
address those risks.
