# Results

The authoritative compact comparison is
[`FINAL_MODEL_METRICS_SUMMARY.md`](FINAL_MODEL_METRICS_SUMMARY.md). It reports
standard super-resolution metrics and event-level geophysical metrics for the
same 1,265 held-out snapshots and ten-model comparison set.

Raw predictions, per-sample arrays, checkpoints, runtime configurations, and
generated figures are intentionally excluded from Git. They may contain large
binary payloads or machine-local paths and can be regenerated with the scripts
documented in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

Plotting code uses projected coordinates in kilometres, signed red-white-blue
wavefield colors centered at zero, and non-negative absolute-error panels. The
native LR panel remains on its `50 x 37` grid; HR and reconstructed fields use
the `200 x 148` grid.
