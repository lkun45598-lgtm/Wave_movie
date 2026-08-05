#!/usr/bin/env python3
"""Full test-set evaluation replicating WDM-paper (Yi et al. 2026) metrics.

Metrics (physical space, per-channel then averaged, all test samples):
  MAE, RMSE, PSNR(fixed MAX), SSIM(K=7), CSI(P90/95/99), HIMSE(P99),
  quantile abs-error (P68.3/93.6/97.5), spectral error.
Handles patch-stitching models (V5) and full-image models (EDM/UNet2d/FNO).
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[0]
TRAINING_DIR = PROJECT_ROOT / "wavelet_resshift"
RESULTS_DIR = PROJECT_ROOT / "results" / "metrics" / "wdm_paper"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TRAINING_DIR))
os.chdir(PROJECT_ROOT)
import numpy as np, torch
from tqdm import tqdm
from utils.helper import load_config
from trainers import _trainer_dict
from wavelet_resshift.evaluation import wdm_metrics as M

CHANS = ['Vx', 'Vy', 'Vz']
QUANTILES = [68.3, 93.6, 97.5]

MODELS = [
    ("V5(ours)", "outputs/nz_wavefield_wavelet_resshift_xyz_4x_v5_f5to59_20260729_033341", "patch"),
    ("EDM",      "outputs/nz_wavefield_edm_xyz_4x_f5to59", "full"),
    ("UNet2d",   "outputs/nz_wavefield_unet2d_xyz_4x_f5to59", "full"),
    ("FNO",      "outputs/nz_wavefield_fno2d_xyz_4x_highmodes_f5to59_20260729_095631", "full"),
]

# Populated by main() after CLI parsing. Importing this module must not require
# external run directories or threshold artifacts.
DATA_MAX = None
CSI_TAUS = None
HIMSE_TAU = None


def build_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate configured models with the WDM-paper metrics."
    )
    parser.add_argument("--wavelet-run", default=MODELS[0][1], type=Path)
    parser.add_argument("--edm-run", default=MODELS[1][1], type=Path)
    parser.add_argument("--unet-run", default=MODELS[2][1], type=Path)
    parser.add_argument("--fno-run", default=MODELS[3][1], type=Path)
    parser.add_argument(
        "--threshold-stats",
        default=RESULTS_DIR / "threshold_stats.npy",
        type=Path,
    )
    parser.add_argument("--output-dir", default=RESULTS_DIR, type=Path)
    return parser


def build(run_dir):
    args = load_config({"config": f"{run_dir}/config.yaml"})
    args["mode"] = "predict"; args.setdefault("data", {})["predict_only"] = True
    args["train"]["distribute"] = False; args["train"]["load_ckpt"] = False
    args["train"]["saving_path"] = run_dir; args["train"]["cuda"] = True; args["train"]["device"] = 0
    args.setdefault("log", {})["log_dir"] = run_dir
    t = _trainer_dict[args["model"]["name"]](args)
    t.load_model(f"{run_dir}/best_model.pth"); t.model.eval()
    return t


def iter_pairs(t, mode):
    """Yield (sr, hr) numpy arrays [H,W,C] in physical space, per test sample."""
    if mode == "patch":
        n = len(t.test_loader.dataset.x)  # full-image count (not patch count)
        for idx in range(n):
            with torch.no_grad():
                res = t._reconstruct_full_image(idx)
            yield res['sr'], res['hr']
    else:
        _norm = t.normalizer['hr'] if isinstance(t.normalizer, dict) else t.normalizer
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=t.use_amp):
            for batch in t.test_loader:
                x, y, _, _, _ = t._parse_batch(batch, t.mask_hr)
                x = x.to(t.device, non_blocking=True); y = y.to(t.device, non_blocking=True)
                yp = t.inference(x, y, output_shape=t._temporal_output_shape(y))
                yp = t._select_center_temporal_output(yp, t.temporal_output_window)
                if _norm is not None:
                    yp = _norm.decode(yp); y = _norm.decode(y)
                sr = yp.float().cpu().numpy(); hr = y.float().cpu().numpy()
                for b in range(sr.shape[0]):
                    yield sr[b], hr[b]


def evaluate(name, run_dir, mode):
    t = build(run_dir)
    acc = {c: {k: [] for k in ['mae','mse','rmse','psnr','ssim','csi','himse','q0','q1','q2','spec']}
           for c in range(3)}
    for sr, hr in tqdm(iter_pairs(t, mode), desc=name):
        for c in range(3):
            a, g = sr[:, :, c], hr[:, :, c]
            acc[c]['mae'].append(M.mae(a, g))
            acc[c]['mse'].append(M.mse(a, g))
            acc[c]['rmse'].append(M.rmse(a, g))
            acc[c]['psnr'].append(M.psnr(a, g, DATA_MAX))
            acc[c]['ssim'].append(M.ssim(a, g, K=7, data_range=DATA_MAX))
            acc[c]['csi'].append(M.csi_mean(a, g, CSI_TAUS))
            acc[c]['himse'].append(M.himse(a, g, HIMSE_TAU))
            acc[c]['spec'].append(M.spectral_error(a, g))
            for qi, q in enumerate(QUANTILES):
                acc[c][f'q{qi}'].append(abs(np.percentile(np.abs(a), q) - np.percentile(np.abs(g), q)))
    del t; torch.cuda.empty_cache()
    return acc


def main(argv=None):
    global DATA_MAX, CSI_TAUS, HIMSE_TAU

    cli = build_parser().parse_args(argv)
    results_dir = cli.output_dir.resolve()
    threshold_path = cli.threshold_stats.resolve()
    if not threshold_path.is_file():
        raise FileNotFoundError(f"threshold stats do not exist: {threshold_path}")
    stats = np.load(threshold_path, allow_pickle=True).item()
    required_stats = {"gmax", "P90", "P95", "P99"}
    missing = sorted(required_stats.difference(stats))
    if missing:
        raise ValueError(f"threshold stats missing keys: {missing}")
    DATA_MAX = float(stats["gmax"])
    CSI_TAUS = [float(stats["P90"]), float(stats["P95"]), float(stats["P99"])]
    HIMSE_TAU = float(stats["P99"])

    results_dir.mkdir(parents=True, exist_ok=True)
    models = [
        ("V5(ours)", cli.wavelet_run, "patch"),
        ("EDM", cli.edm_run, "full"),
        ("UNet2d", cli.unet_run, "full"),
        ("FNO", cli.fno_run, "full"),
    ]
    keys = ['mae','mse','rmse','psnr','ssim','csi','himse','q0','q1','q2','spec']
    out = {}
    for name, run_dir, mode in models:
        acc = evaluate(name, run_dir, mode)
        # average over channels
        avg = {k: float(np.mean([np.mean(acc[c][k]) for c in range(3)])) for k in keys}
        # per-channel averages too
        per_ch = {CHANS[c]: {k: float(np.mean(acc[c][k])) for k in keys} for c in range(3)}
        out[name] = {'avg': avg, 'per_channel': per_ch}
        # per-sample arrays (for stats / plots without re-inference)
        np.savez(results_dir / f'per_sample_{name.replace("(","_").replace(")","")}.npz',
                 **{f'{CHANS[c]}_{k}': np.array(acc[c][k]) for c in range(3) for k in keys})
    with (results_dir / "wdm_eval_results.json").open("w", encoding="utf-8") as stream:
        json.dump(out, stream, indent=2)

    print("\n" + "=" * 100)
    print("WDM-paper metrics, full test set (physical space, avg over Vx/Vy/Vz)")
    print("=" * 100)
    hdr = f"{'model':<10}{'MAE↓':>10}{'RMSE↓':>10}{'PSNR↑':>9}{'SSIM↑':>8}{'CSI↑':>8}{'HIMSE↓':>11}{'SpecErr↓':>10}"
    print(hdr); print("-" * 100)
    for name in out:
        m = out[name]['avg']
        print(f"{name:<10}{m['mae']:>10.6f}{m['rmse']:>10.6f}{m['psnr']:>9.3f}{m['ssim']:>8.4f}"
              f"{m['csi']:>8.4f}{m['himse']:>11.2e}{m['spec']:>10.4f}")
    print("\nQuantile abs-error (|amp| percentiles):")
    print(f"{'model':<10}{'P68.3↓':>10}{'P93.6↓':>10}{'P97.5↓':>10}")
    for name in out:
        m = out[name]['avg']
        print(f"{name:<10}{m['q0']:>10.6f}{m['q1']:>10.6f}{m['q2']:>10.6f}")


if __name__ == "__main__":
    main()
