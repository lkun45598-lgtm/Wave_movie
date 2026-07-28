#!/usr/bin/env python3
"""
物理空间评估 max_frame=70 模型
"""

import sys
sys.path.insert(0, 'Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked')

import torch
import numpy as np
from pathlib import Path
import yaml
from tqdm import tqdm
import pandas as pd

from datasets import OceanNPYDataset
from models.resshift.resshift import build_resshift_model
from utils.metrics import calculate_ssim

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def load_model(config, ckpt_path, device):
    # 构建ResShift模型
    model = build_resshift_model(
        model_config=config['resshift']['model'],
        diffusion_config=config['resshift']['diffusion'],
        in_channels=config['model']['in_channels'],
        out_channels=config['model']['out_channels']
    )
    model = model.to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    if 'model' in ckpt:
        model.load_state_dict(ckpt['model'])
    else:
        model.load_state_dict(ckpt)

    model.eval()
    return model

def evaluate_physical(config_path, output_dir):
    # 加载配置
    config = load_config(config_path)
    output_dir = Path(output_dir)

    # 设备
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # 加载模型
    ckpt_path = output_dir / 'best_model.pth'
    print(f"Loading model from {ckpt_path}")
    model = load_model(config, ckpt_path, device)

    # 构建数据集
    print("Loading dataset...")
    dataset = OceanNPYDataset(config['data'])

    # 获取test数据加载器
    test_dataset = dataset.test_dataset

    # 获取归一化器
    hr_normalizer = dataset.hr_normalizer
    lr_normalizer = dataset.lr_normalizer

    print(f"Test samples: {len(test_dataset)}")
    print(f"Evaluating in physical space (denormalized)...")

    # 评估
    results = []

    with torch.no_grad():
        for idx in tqdm(range(len(test_dataset)), desc="Evaluating"):
            sample = test_dataset[idx]

            # 输入
            lr = sample['lr'].unsqueeze(0).to(device)  # [1, C, H, W]
            hr = sample['hr'].unsqueeze(0).to(device)  # [1, C, H, W]

            # 预测
            sr = model(lr)  # [1, C, H, W]

            # 转换到物理空间
            # 注意：需要reshape到正确的形状
            C, H, W = hr.shape[1:]

            # HR denormalize
            hr_phys = hr.permute(0, 2, 3, 1).reshape(-1, C)  # [H*W, C]
            hr_phys = hr_normalizer.denormalize(hr_phys.cpu().numpy())
            hr_phys = hr_phys.reshape(H, W, C)

            # SR denormalize (使用HR normalizer，因为SR是HR空间的预测)
            sr_phys = sr.permute(0, 2, 3, 1).reshape(-1, C)  # [H*W, C]
            sr_phys = hr_normalizer.denormalize(sr_phys.cpu().numpy())
            sr_phys = sr_phys.reshape(H, W, C)

            # 获取文件名
            filename = test_dataset.filenames[idx]

            # 按通道计算指标
            channels = config['data'].get('hr_dyn_vars', ['Vx', 'Vy', 'Vz'])

            for ch_idx, ch_name in enumerate(channels):
                hr_ch = hr_phys[:, :, ch_idx]
                sr_ch = sr_phys[:, :, ch_idx]

                # 计算RMSE
                rmse = np.sqrt(np.mean((sr_ch - hr_ch)**2))

                # 计算PSNR
                mse = np.mean((sr_ch - hr_ch)**2)
                if mse > 0:
                    data_range = np.max(hr_ch) - np.min(hr_ch)
                    if data_range > 0:
                        psnr = 20 * np.log10(data_range / np.sqrt(mse))
                    else:
                        psnr = float('inf')
                else:
                    psnr = float('inf')

                # 计算SSIM
                data_range = np.max(hr_ch) - np.min(hr_ch)
                if data_range > 1e-10:
                    ssim = calculate_ssim(
                        torch.from_numpy(hr_ch).unsqueeze(0).unsqueeze(0),
                        torch.from_numpy(sr_ch).unsqueeze(0).unsqueeze(0),
                        data_range=data_range
                    ).item()
                else:
                    ssim = 0.0

                results.append({
                    'idx': idx,
                    'filename': filename,
                    'channel': ch_name,
                    'PSNR': psnr,
                    'RMSE': rmse,
                    'SSIM': ssim
                })

    # 保存结果
    df = pd.DataFrame(results)

    # 转换为宽格式（每行一个样本，每个通道的指标作为列）
    df_wide = df.pivot_table(
        index=['idx', 'filename'],
        columns='channel',
        values=['PSNR', 'RMSE', 'SSIM']
    )
    df_wide.columns = ['_'.join(col).strip() for col in df_wide.columns.values]
    df_wide = df_wide.reset_index()

    csv_path = output_dir / 'testset_metrics.csv'
    df_wide.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")

    # 打印统计
    print("\n" + "="*80)
    print("Physical Space Metrics (per channel):")
    print("="*80)
    for ch in channels:
        ch_data = df[df['channel'] == ch]
        print(f"\n{ch}:")
        print(f"  PSNR: {ch_data['PSNR'].mean():.2f} ± {ch_data['PSNR'].std():.2f} dB")
        print(f"  RMSE: {ch_data['RMSE'].mean():.6f} ± {ch_data['RMSE'].std():.6f}")
        print(f"  SSIM: {ch_data['SSIM'].mean():.4f} ± {ch_data['SSIM'].std():.4f}")

    print("\n" + "="*80)
    print("Overall (average across channels):")
    print("="*80)
    print(f"PSNR: {df['PSNR'].mean():.2f} dB")
    print(f"RMSE: {df['RMSE'].mean():.6f}")
    print(f"SSIM: {df['SSIM'].mean():.4f}")

if __name__ == '__main__':
    config_path = 'configs/nz_wavefield_resshift_xyz_4x_filtered_70.yaml'
    output_dir = 'outputs/nz_wavefield_resshift_xyz_4x_filtered_70'

    evaluate_physical(config_path, output_dir)
