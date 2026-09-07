#!/usr/bin/env python3
"""Evaluate every trained ablation variant with the same protocol as the main
WDM-paper table: physical space, full-field overlap-stitch reconstruction over
all 1265 test samples, per-channel then averaged.

Reuses build()/evaluate() and the frozen threshold stats from
evaluate_wdm_paper_metrics.py so ablation numbers are directly comparable to
Table 1. Every variant here is a patch-stitching model (wavelet variants and
the spatial-domain ResShift both reconstruct via overlapping patches).

Outputs:
  results/metrics/ablation/wdm_ablation_results.json
  results/metrics/ablation/per_sample_<variant>.npz
  prints a compact table.

Usage:
  python3 scripts/evaluate_ablation.py --gpu 0
  python3 scripts/evaluate_ablation.py --gpu 7 \
    --ablation-dir outputs/final_clean_ablation_6gpu_bs96_20260906 \
    --out-dir results/metrics/final_clean_ablation_6gpu_bs96_20260906 \
    --variants final_full final_spatial
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[0]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "wavelet_resshift"))
os.chdir(PROJECT_ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import scripts.evaluate_wdm_paper_metrics as W  # noqa: E402

ABLATION_DIR = PROJECT_ROOT / "outputs" / "ablation"
OUT_DIR = PROJECT_ROOT / "results" / "metrics" / "ablation"
THRESHOLD = PROJECT_ROOT / "results" / "metrics" / "wdm_paper" / "threshold_stats.npy"

# variant -> reconstruction mode. All variants stitch patches, including the
# spatial-domain ResShift (a1); its trainer also exposes _reconstruct_full_image.
VARIANTS = [
    "full",
    "a1_spatial_resshift",
    "b1_no_aux",
    "b2_no_source_geometry",
    "c1_no_joint_mixers",
    "c2_no_wavefront",
    "d1_no_structure_losses",
    "d2_no_wavelet_loss",
    "g1_no_wavefront_stack",
    "g2_no_all_losses",
    "g3_no_4components",
    "g4_minimal",
]
KEYS = ['mae', 'mse', 'rmse', 'psnr', 'ssim', 'csi', 'himse', 'q0', 'q1', 'q2', 'spec']


def latest_run(variant, ablation_dir=ABLATION_DIR):
    runs = sorted(glob.glob(str(Path(ablation_dir) / f"{variant}_*")))
    runs = [r for r in runs if (Path(r) / "best_model.pth").is_file()]
    if not runs:
        return None
    return runs[-1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--ablation-dir", type=Path, default=ABLATION_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--variants", nargs="*", default=VARIANTS)
    ap.add_argument("--limit", type=int, default=0,
                    help="cap samples for a quick check (0 = all 1265)")
    args = ap.parse_args(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))

    if not THRESHOLD.is_file():
        raise FileNotFoundError(f"threshold stats do not exist: {THRESHOLD}")
    stats = np.load(THRESHOLD, allow_pickle=True).item()
    W.DATA_MAX = float(stats["gmax"])
    W.CSI_TAUS = [float(stats["P90"]), float(stats["P95"]), float(stats["P99"])]
    W.HIMSE_TAU = float(stats["P99"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for variant in args.variants:
        run = latest_run(variant, args.ablation_dir)
        if run is None:
            print(f"[skip] {variant}: no finished run with best_model.pth")
            continue
        print(f"[eval] {variant}  <- {run}")
        acc = evaluate_capped(variant, run, args.limit)
        avg = {k: float(np.mean([np.mean(acc[c][k]) for c in range(3)])) for k in KEYS}
        per_ch = {W.CHANS[c]: {k: float(np.mean(acc[c][k])) for k in KEYS}
                  for c in range(3)}
        out[variant] = {"avg": avg, "per_channel": per_ch, "run": run}
        np.savez(args.out_dir / f"per_sample_{variant}.npz",
                 **{f"{W.CHANS[c]}_{k}": np.array(acc[c][k])
                    for c in range(3) for k in KEYS})
        m = avg
        print(f"       PSNR={m['psnr']:.3f}  SSIM={m['ssim']:.4f}  CSI={m['csi']:.4f}  "
              f"RMSE={m['rmse']:.3e}  MAE={m['mae']:.3e}  SpecErr={m['spec']:.4f}")

    (args.out_dir / "wdm_ablation_results.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")

    print("\n" + "=" * 92)
    print("Ablation — WDM-paper metrics (physical space, full test set, avg Vx/Vy/Vz)")
    print("=" * 92)
    print(f"{'variant':<24}{'MAE↓':>10}{'RMSE↓':>10}{'PSNR↑':>9}{'SSIM↑':>8}"
          f"{'CSI↑':>8}{'SpecErr↓':>11}")
    print("-" * 92)
    for v in out:
        m = out[v]["avg"]
        print(f"{v:<24}{m['mae']:>10.6f}{m['rmse']:>10.6f}{m['psnr']:>9.3f}"
              f"{m['ssim']:>8.4f}{m['csi']:>8.4f}{m['spec']:>11.4f}")
    print(f"\nsaved: {args.out_dir/'wdm_ablation_results.json'}")


def evaluate_capped(name, run_dir, limit):
    """Same as W.evaluate but optionally caps the number of samples."""
    if not limit:
        return W.evaluate(name, run_dir, "patch")
    t = W.build(run_dir)
    acc = {c: {k: [] for k in KEYS} for c in range(3)}
    for i, (sr, hr) in enumerate(W.iter_pairs(t, "patch")):
        if i >= limit:
            break
        for c in range(3):
            a, g = sr[:, :, c], hr[:, :, c]
            acc[c]['mae'].append(W.M.mae(a, g))
            acc[c]['mse'].append(W.M.mse(a, g))
            acc[c]['rmse'].append(W.M.rmse(a, g))
            acc[c]['psnr'].append(W.M.psnr(a, g, W.DATA_MAX))
            acc[c]['ssim'].append(W.M.ssim(a, g, K=7, data_range=W.DATA_MAX))
            acc[c]['csi'].append(W.M.csi_mean(a, g, W.CSI_TAUS))
            acc[c]['himse'].append(W.M.himse(a, g, W.HIMSE_TAU))
            acc[c]['spec'].append(W.M.spectral_error(a, g))
            for qi, q in enumerate(W.QUANTILES):
                acc[c][f'q{qi}'].append(
                    abs(np.percentile(np.abs(a), q) - np.percentile(np.abs(g), q)))
    del t
    torch.cuda.empty_cache()
    return acc


if __name__ == "__main__":
    main()
