#!/usr/bin/env python3
"""在相同的测试样本上公平对比两个模型的物理空间指标"""
import sys
TRAIN_DIR = "/data1/user/lz/wave_movie_new/Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked"
sys.path.insert(0, TRAIN_DIR)

from utils.helper import load_config, set_seed
from trainers import _trainer_dict
import torch
import numpy as np
from tqdm import tqdm
import yaml

def psnr(sr, hr):
    mse = np.mean((sr - hr) ** 2)
    rng = hr.max() - hr.min()
    return 20 * np.log10(rng / np.sqrt(mse)) if mse > 0 and rng > 0 else float("inf")

def ssim(sr, hr):
    mu_x, mu_y = sr.mean(), hr.mean()
    vx, vy = sr.var(), hr.var()
    cov = ((sr - mu_x) * (hr - mu_y)).mean()
    c1, c2 = 1e-4, 9e-4
    return (2*mu_x*mu_y + c1) * (2*cov + c2) / ((mu_x**2 + mu_y**2 + c1) * (vx + vy + c2))

def evaluate_model(run_dir, sample_indices):
    """评估指定样本"""
    cfg_path = f"{run_dir}/config.yaml"

    # 使用load_config加载配置（传入dict参数）
    args = load_config({"config": cfg_path})
    args["mode"] = "predict"
    args.setdefault("data", {})["predict_only"] = True
    args["train"]["distribute"] = False  # 关键：禁用分布式训练
    args["train"]["load_ckpt"] = False
    args["train"]["saving_path"] = run_dir
    args["train"]["cuda"] = True
    args["train"]["device"] = 0
    args.setdefault("log", {})["log_dir"] = run_dir

    # 加载checkpoint
    ckpt_path = f"{run_dir}/best_model.pth"

    # 初始化trainer
    trainer_cls = _trainer_dict[args["model"]["name"]]
    trainer = trainer_cls(args)
    trainer.load_model(ckpt_path)
    trainer.model.eval()

    results = {'Vx': [], 'Vy': [], 'Vz': []}

    with torch.no_grad():
        for idx in tqdm(sample_indices, desc=f"Eval {run_dir.split('/')[-1][:20]}"):
            res = trainer._reconstruct_full_image(idx)
            sr, hr = res['sr'], res['hr']

            for c, ch in enumerate(['Vx', 'Vy', 'Vz']):
                sr_c, hr_c = sr[..., c], hr[..., c]
                p = psnr(sr_c, hr_c)
                s = ssim(sr_c, hr_c)
                results[ch].append({'psnr': p, 'ssim': s})

    return results

# 使用frame 0-69的前100个样本做公平对比
sample_indices = list(range(100))

print("=" * 80)
print("公平对比：相同测试样本上的物理空间指标")
print("=" * 80)

# 评估两个模型
results_80 = evaluate_model('outputs/nz_wavefield_resshift_xyz_4x_filtered', sample_indices)
results_70 = evaluate_model('outputs/nz_wavefield_resshift_xyz_4x_filtered_70', sample_indices)

# 对比结果
print("\n" + "=" * 80)
print("结果对比（100个样本）")
print("=" * 80)

for ch in ['Vx', 'Vy', 'Vz']:
    psnr_80 = np.mean([r['psnr'] for r in results_80[ch]])
    ssim_80 = np.mean([r['ssim'] for r in results_80[ch]])
    psnr_70 = np.mean([r['psnr'] for r in results_70[ch]])
    ssim_70 = np.mean([r['ssim'] for r in results_70[ch]])

    print(f"\n[{ch}]")
    print(f"  max_frame=80: PSNR={psnr_80:.2f} dB, SSIM={ssim_80:.3f}")
    print(f"  max_frame=70: PSNR={psnr_70:.2f} dB, SSIM={ssim_70:.3f}")
    print(f"  差异: ΔPSNR={psnr_70-psnr_80:+.2f} dB, ΔSSIM={ssim_70-ssim_80:+.3f}")

# 全通道汇总
all_psnr_80 = [r['psnr'] for ch in ['Vx', 'Vy', 'Vz'] for r in results_80[ch]]
all_ssim_80 = [r['ssim'] for ch in ['Vx', 'Vy', 'Vz'] for r in results_80[ch]]
all_psnr_70 = [r['psnr'] for ch in ['Vx', 'Vy', 'Vz'] for r in results_70[ch]]
all_ssim_70 = [r['ssim'] for ch in ['Vx', 'Vy', 'Vz'] for r in results_70[ch]]

print(f"\n[全通道汇总]")
print(f"  max_frame=80: PSNR={np.mean(all_psnr_80):.2f} dB, SSIM={np.mean(all_ssim_80):.3f}")
print(f"  max_frame=70: PSNR={np.mean(all_psnr_70):.2f} dB, SSIM={np.mean(all_ssim_70):.3f}")
print(f"  差异: ΔPSNR={np.mean(all_psnr_70)-np.mean(all_psnr_80):+.2f} dB, ΔSSIM={np.mean(all_ssim_70)-np.mean(all_ssim_80):+.3f}")
