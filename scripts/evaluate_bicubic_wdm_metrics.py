#!/usr/bin/env python3
"""Bicubic baseline: upsample LR (physical space) 4x -> HR resolution, compute
the same WDM-paper metrics over the full test set. Uses any trainer's dataset +
normalizers to get physical LR/HR pairs."""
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

S = np.load(RESULTS_DIR / "threshold_stats.npy", allow_pickle=True).item()
DATA_MAX = S['gmax']; CSI_TAUS = [S['P90'], S['P95'], S['P99']]; HIMSE_TAU = S['P99']
QUANTILES = [68.3, 93.6, 97.5]
RUN = "outputs/nz_wavefield_unet2d_xyz_4x_f5to59"  # any run for dataset access

args = load_config({"config": f"{RUN}/config.yaml"})
args["mode"] = "predict"; args.setdefault("data", {})["predict_only"] = True
args["train"]["distribute"] = False; args["train"]["load_ckpt"] = False
args["train"]["saving_path"] = RUN; args["train"]["cuda"] = True; args["train"]["device"] = 0
args.setdefault("log", {})["log_dir"] = RUN
t = _trainer_dict[args["model"]["name"]](args)
nh = t.normalizer['hr'] if isinstance(t.normalizer, dict) else t.normalizer
nl = t.normalizer['lr'] if isinstance(t.normalizer, dict) else t.normalizer

acc = {c: {k: [] for k in ['mae','mse','rmse','psnr','ssim','csi','himse','q0','q1','q2','spec']} for c in range(3)}
with torch.no_grad():
    for batch in tqdm(t.test_loader, desc="Bicubic"):
        x, y, _, _, _ = t._parse_batch(batch, t.mask_hr)
        lr_phys = nl.decode(x[..., :3].cpu())              # physical LR [B,h,w,3]
        hr_phys = nh.decode(y.cpu())                        # physical HR [B,H,W,3]
        H, W = hr_phys.shape[1], hr_phys.shape[2]
        up = F.interpolate(lr_phys.permute(0,3,1,2), size=(H,W), mode='bicubic', align_corners=False).permute(0,2,3,1)
        sr = up.float().numpy(); hr = hr_phys.float().numpy()
        for b in range(sr.shape[0]):
            for c in range(3):
                a, g = sr[b,:,:,c], hr[b,:,:,c]
                acc[c]['mae'].append(M.mae(a,g)); acc[c]['mse'].append(M.mse(a,g)); acc[c]['rmse'].append(M.rmse(a,g))
                acc[c]['psnr'].append(M.psnr(a,g,DATA_MAX)); acc[c]['ssim'].append(M.ssim(a,g,7,DATA_MAX))
                acc[c]['csi'].append(M.csi_mean(a,g,CSI_TAUS)); acc[c]['himse'].append(M.himse(a,g,HIMSE_TAU))
                acc[c]['spec'].append(M.spectral_error(a,g))
                for qi,q in enumerate(QUANTILES):
                    acc[c][f'q{qi}'].append(abs(np.percentile(np.abs(a),q)-np.percentile(np.abs(g),q)))

keys = ['mae','mse','rmse','psnr','ssim','csi','himse','q0','q1','q2','spec']
CHANS = ['Vx','Vy','Vz']
avg = {k: float(np.mean([np.mean(acc[c][k]) for c in range(3)])) for k in keys}
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
with (RESULTS_DIR / "bicubic_results.json").open("w", encoding="utf-8") as stream:
    json.dump(avg, stream, indent=2)
np.savez(RESULTS_DIR / "per_sample_Bicubic.npz",
         **{f'{CHANS[c]}_{k}': np.array(acc[c][k]) for c in range(3) for k in keys})
print("\n=== Bicubic baseline (full test set, physical space) ===")
print(f"MAE={avg['mae']:.6f} MSE={avg['mse']:.3e} RMSE={avg['rmse']:.6f} PSNR={avg['psnr']:.3f} "
      f"SSIM={avg['ssim']:.4f} CSI={avg['csi']:.4f} HIMSE={avg['himse']:.3e} Spec={avg['spec']:.4f}")
print(f"Quantile: P68.3={avg['q0']:.6f} P93.6={avg['q1']:.6f} P97.5={avg['q2']:.6f}")
