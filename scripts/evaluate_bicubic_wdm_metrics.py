#!/usr/bin/env python3
"""Bicubic baseline: upsample LR (physical space) 4x -> HR resolution, compute
the same WDM-paper metrics over the full test set. Uses any trainer's dataset +
normalizers to get physical LR/HR pairs."""
import argparse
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
import numpy as np, torch, json
import torch.nn.functional as F
from tqdm import tqdm
from utils.helper import load_config
from trainers import _trainer_dict
from wavelet_resshift.evaluation import wdm_metrics as M

QUANTILES = [68.3, 93.6, 97.5]
DEFAULT_RUN = "outputs/nz_wavefield_unet2d_xyz_4x_f5to59"


def build_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate the bicubic baseline with WDM-paper metrics."
    )
    parser.add_argument("--run", default=DEFAULT_RUN, type=Path)
    parser.add_argument(
        "--threshold-stats",
        default=RESULTS_DIR / "threshold_stats.npy",
        type=Path,
    )
    parser.add_argument("--output-dir", default=RESULTS_DIR, type=Path)
    return parser


def main(argv=None):
    cli = build_parser().parse_args(argv)
    run_dir = cli.run.resolve()
    threshold_path = cli.threshold_stats.resolve()
    output_dir = cli.output_dir.resolve()
    if not threshold_path.is_file():
        raise FileNotFoundError(f"threshold stats do not exist: {threshold_path}")
    stats = np.load(threshold_path, allow_pickle=True).item()
    required_stats = {"gmax", "P90", "P95", "P99"}
    missing = sorted(required_stats.difference(stats))
    if missing:
        raise ValueError(f"threshold stats missing keys: {missing}")
    data_max = float(stats["gmax"])
    csi_taus = [float(stats["P90"]), float(stats["P95"]), float(stats["P99"])]
    himse_tau = float(stats["P99"])

    args = load_config({"config": str(run_dir / "config.yaml")})
    args["mode"] = "predict"
    args.setdefault("data", {})["predict_only"] = True
    args["train"]["distribute"] = False
    args["train"]["load_ckpt"] = False
    args["train"]["saving_path"] = str(run_dir)
    args["train"]["cuda"] = True
    args["train"]["device"] = 0
    args.setdefault("log", {})["log_dir"] = str(run_dir)
    trainer = _trainer_dict[args["model"]["name"]](args)
    nh = trainer.normalizer['hr'] if isinstance(trainer.normalizer, dict) else trainer.normalizer
    nl = trainer.normalizer['lr'] if isinstance(trainer.normalizer, dict) else trainer.normalizer

    metric_names = ['mae', 'mse', 'rmse', 'psnr', 'ssim', 'csi', 'himse', 'q0', 'q1', 'q2', 'spec']
    acc = {c: {k: [] for k in metric_names} for c in range(3)}
    with torch.no_grad():
        for batch in tqdm(trainer.test_loader, desc="Bicubic"):
            x, y, _, _, _ = trainer._parse_batch(batch, trainer.mask_hr)
            lr_phys = nl.decode(x[..., :3].cpu())
            hr_phys = nh.decode(y.cpu())
            height, width = hr_phys.shape[1], hr_phys.shape[2]
            up = F.interpolate(
                lr_phys.permute(0, 3, 1, 2),
                size=(height, width),
                mode='bicubic',
                align_corners=False,
            ).permute(0, 2, 3, 1)
            sr = up.float().numpy()
            hr = hr_phys.float().numpy()
            for batch_index in range(sr.shape[0]):
                for channel in range(3):
                    prediction = sr[batch_index, :, :, channel]
                    target = hr[batch_index, :, :, channel]
                    acc[channel]['mae'].append(M.mae(prediction, target))
                    acc[channel]['mse'].append(M.mse(prediction, target))
                    acc[channel]['rmse'].append(M.rmse(prediction, target))
                    acc[channel]['psnr'].append(M.psnr(prediction, target, data_max))
                    acc[channel]['ssim'].append(M.ssim(prediction, target, 7, data_max))
                    acc[channel]['csi'].append(M.csi_mean(prediction, target, csi_taus))
                    acc[channel]['himse'].append(M.himse(prediction, target, himse_tau))
                    acc[channel]['spec'].append(M.spectral_error(prediction, target))
                    for quantile_index, quantile in enumerate(QUANTILES):
                        acc[channel][f'q{quantile_index}'].append(
                            abs(
                                np.percentile(np.abs(prediction), quantile)
                                - np.percentile(np.abs(target), quantile)
                            )
                        )

    avg = {
        name: float(np.mean([np.mean(acc[channel][name]) for channel in range(3)]))
        for name in metric_names
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    channel_names = ['Vx', 'Vy', 'Vz']
    with (output_dir / "bicubic_results.json").open("w", encoding="utf-8") as stream:
        json.dump(avg, stream, indent=2)
    np.savez(
        output_dir / "per_sample_Bicubic.npz",
        **{
            f'{channel_names[channel]}_{name}': np.array(acc[channel][name])
            for channel in range(3)
            for name in metric_names
        },
    )
    print("\n=== Bicubic baseline (full test set, physical space) ===")
    print(
        f"MAE={avg['mae']:.6f} MSE={avg['mse']:.3e} RMSE={avg['rmse']:.6f} "
        f"PSNR={avg['psnr']:.3f} SSIM={avg['ssim']:.4f} CSI={avg['csi']:.4f} "
        f"HIMSE={avg['himse']:.3e} Spec={avg['spec']:.4f}"
    )
    print(
        f"Quantile: P68.3={avg['q0']:.6f} P93.6={avg['q1']:.6f} "
        f"P97.5={avg['q2']:.6f}"
    )


if __name__ == "__main__":
    main()
