#!/usr/bin/env python3
"""
简单直接的物理空间评估：加载模型，推理测试集，计算指标
"""

import sys
import os
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import yaml
from pathlib import Path

# 添加路径
sys.path.insert(0, 'Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked')

from datasets.OceanNPY import OceanNPYDataset
from models.resshift.models.script_util import create_gaussian_diffusion
from models.resshift.models.unet import UNetModelSwin

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)

def build_model(config, device):
    """构建ResShift模型"""
    # 构建UNet
    model_params = config['resshift']['model']['params']
    unet = UNetModelSwin(**model_params).to(device)

    # 构建扩散模型
    diffusion_params = config['resshift']['diffusion']['params']
    diffusion = create_gaussian_diffusion(**diffusion_params)

    # 返回unet和diffusion
    return unet, diffusion

def calculate_metrics(pred, target):
    """计算PSNR, RMSE, SSIM"""
    # RMSE
    rmse = np.sqrt(np.mean((pred - target)**2))

    # PSNR
    mse = np.mean((pred - target)**2)
    if mse > 1e-10:
        data_range = np.max(target) - np.min(target)
        psnr = 20 * np.log10(data_range / np.sqrt(mse)) if data_range > 0 else 0
    else:
        psnr = 100

    # SSIM (简化版)
    from skimage.metrics import structural_similarity
    data_range = np.max(target) - np.min(target)
    ssim = structural_similarity(target, pred, data_range=data_range) if data_range > 0 else 1.0

    return psnr, rmse, ssim

def main():
    config_path = 'configs/nz_wavefield_resshift_xyz_4x_filtered_70.yaml'
    ckpt_path = 'outputs/nz_wavefield_resshift_xyz_4x_filtered_70/best_model.pth'
    output_dir = Path('outputs/nz_wavefield_resshift_xyz_4x_filtered_70')

    print("加载配置...", flush=True)
    config = load_config(config_path)
    print("配置加载完成", flush=True)

    device = torch.device('cuda:0')

    print("构建数据集...")
    dataset = OceanNPYDataset(config['data'])
    test_dataset = dataset.test_dataset

    print(f"测试集样本数: {len(test_dataset)}")

    print("加载模型...", flush=True)
    unet, diffusion = build_model(config, device)

    ckpt = torch.load(ckpt_path, map_location=device)
    # checkpoint只保存了unet的权重
    if 'model' in ckpt:
        state_dict = ckpt['model']
    else:
        state_dict = ckpt

    # 加载unet权重
    unet.load_state_dict(state_dict, strict=False)
    unet.eval()
    print("模型加载完成", flush=True)

    print("开始推理...", flush=True)
    results = []

    with torch.no_grad():
        for idx in tqdm(range(len(test_dataset))):
            sample = test_dataset[idx]

            # test_dataset返回tuple: (lr, hr, mask, meta, filename)
            if isinstance(sample, tuple):
                lr = sample[0].unsqueeze(0).to(device)  # [1, C, H, W]
                hr = sample[1].unsqueeze(0).to(device)  # [1, C, H, W]
            else:
                lr = sample['lr'].unsqueeze(0).to(device)
                hr = sample['hr'].unsqueeze(0).to(device)

            # 推理 - 使用扩散模型采样
            sr = diffusion.p_sample_loop(
                unet,
                (lr.shape[0], hr.shape[1], hr.shape[2], hr.shape[3]),
                model_kwargs={'lq': lr}
            )

            # 转到numpy并反归一化到物理空间
            hr_np = hr[0].cpu().numpy().transpose(1, 2, 0)  # [H, W, C]
            sr_np = sr[0].cpu().numpy().transpose(1, 2, 0)  # [H, W, C]

            # 反归一化
            hr_normalizer = dataset.hr_normalizer
            H, W, C = hr_np.shape
            hr_phys = hr_normalizer.denormalize(hr_np.reshape(-1, C)).reshape(H, W, C)
            sr_phys = hr_normalizer.denormalize(sr_np.reshape(-1, C)).reshape(H, W, C)

            # 获取文件名
            filename = test_dataset.filenames[idx]

            # 计算每个通道的指标
            channels = config['data'].get('hr_dyn_vars', ['Vx', 'Vy', 'Vz'])
            row = {'idx': idx, 'filename': filename}

            for ch_idx, ch_name in enumerate(channels):
                psnr, rmse, ssim = calculate_metrics(
                    sr_phys[:, :, ch_idx],
                    hr_phys[:, :, ch_idx]
                )
                row[f'{ch_name}_psnr'] = psnr
                row[f'{ch_name}_rmse'] = rmse
                row[f'{ch_name}_ssim'] = ssim

            results.append(row)

    # 保存结果
    df = pd.DataFrame(results)
    csv_path = output_dir / 'testset_metrics.csv'
    df.to_csv(csv_path, index=False)

    print(f"\n结果已保存到: {csv_path}")

    # 打印统计
    print("\n物理空间指标统计:")
    for ch in ['Vx', 'Vy', 'Vz']:
        print(f"\n{ch}:")
        print(f"  PSNR: {df[f'{ch}_psnr'].mean():.2f} dB")
        print(f"  RMSE: {df[f'{ch}_rmse'].mean():.6f}")
        print(f"  SSIM: {df[f'{ch}_ssim'].mean():.4f}")

if __name__ == '__main__':
    main()
