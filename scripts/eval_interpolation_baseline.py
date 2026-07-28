#!/usr/bin/env python3
"""传统插值方法作为baseline评估

对比方法：
- Bicubic插值
- Lanczos插值
与Resshift模型在相同测试集上的表现对比
"""
import sys
sys.path.insert(0, 'Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked')

import numpy as np
from scipy import ndimage
import cv2
from tqdm import tqdm
import pandas as pd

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

def bicubic_upscale(lr, scale=4):
    """使用Bicubic插值上采样"""
    h, w, c = lr.shape
    H, W = h * scale, w * scale
    sr = np.zeros((H, W, c), dtype=lr.dtype)
    for ch in range(c):
        sr[:, :, ch] = cv2.resize(lr[:, :, ch], (W, H), interpolation=cv2.INTER_CUBIC)
    return sr

def lanczos_upscale(lr, scale=4):
    """使用Lanczos插值上采样"""
    h, w, c = lr.shape
    H, W = h * scale, w * scale
    sr = np.zeros((H, W, c), dtype=lr.dtype)
    for ch in range(c):
        sr[:, :, ch] = cv2.resize(lr[:, :, ch], (W, H), interpolation=cv2.INTER_LANCZOS4)
    return sr

def evaluate_interpolation(method_name, upscale_func, data_path, num_samples=100):
    """评估插值方法"""
    print(f"\n{'='*80}")
    print(f"评估方法: {method_name}")
    print(f"{'='*80}")

    # 加载数据
    data = np.load(data_path)
    lr_test = data['lr_test']  # [N, h, w, C]
    hr_test = data['hr_test']  # [N, H, W, C]

    n_total = len(lr_test)
    n = min(num_samples, n_total)
    print(f"测试集样本数: {n_total}, 评估: {n}")

    results = {'Vx': [], 'Vy': [], 'Vz': []}

    for i in tqdm(range(n), desc=method_name):
        lr = lr_test[i]
        hr = hr_test[i]

        # 插值上采样
        sr = upscale_func(lr, scale=4)

        # 逐通道计算指标
        for c, ch in enumerate(['Vx', 'Vy', 'Vz']):
            sr_c, hr_c = sr[:, :, c], hr[:, :, c]
            p = psnr(sr_c, hr_c)
            s = ssim(sr_c, hr_c)
            r = float(np.sqrt(np.mean((sr_c - hr_c) ** 2)))
            results[ch].append({'psnr': p, 'ssim': s, 'rmse': r})

    # 统计结果
    print(f"\n结果统计:")
    all_results = []
    for ch in ['Vx', 'Vy', 'Vz']:
        psnr_vals = [r['psnr'] for r in results[ch]]
        ssim_vals = [r['ssim'] for r in results[ch]]
        rmse_vals = [r['rmse'] for r in results[ch]]

        print(f"\n[{ch}]")
        print(f"  PSNR: mean={np.mean(psnr_vals):.2f} dB, std={np.std(psnr_vals):.2f}")
        print(f"  SSIM: mean={np.mean(ssim_vals):.3f}, std={np.std(ssim_vals):.3f}")
        print(f"  RMSE: mean={np.mean(rmse_vals):.4f}, std={np.std(rmse_vals):.4f}")

        all_results.extend(psnr_vals)

    print(f"\n[全通道汇总]")
    all_psnr = [r['psnr'] for ch in ['Vx', 'Vy', 'Vz'] for r in results[ch]]
    all_ssim = [r['ssim'] for ch in ['Vx', 'Vy', 'Vz'] for r in results[ch]]
    all_rmse = [r['rmse'] for ch in ['Vx', 'Vy', 'Vz'] for r in results[ch]]
    print(f"  PSNR: mean={np.mean(all_psnr):.2f} dB")
    print(f"  SSIM: mean={np.mean(all_ssim):.3f}")
    print(f"  RMSE: mean={np.mean(all_rmse):.4f}")

    return {
        'method': method_name,
        'psnr_mean': np.mean(all_psnr),
        'psnr_std': np.std(all_psnr),
        'ssim_mean': np.mean(all_ssim),
        'ssim_std': np.std(all_ssim),
        'rmse_mean': np.mean(all_rmse),
        'rmse_std': np.std(all_rmse),
    }

if __name__ == "__main__":
    # 数据路径（需要先从dataset中提取测试集）
    # 这里假设有一个预处理好的npz文件

    print("="*80)
    print("插值方法Baseline评估")
    print("="*80)

    # 注意：需要先准备测试数据
    # 可以从dataset中提取：
    print("\n⚠️  需要先准备测试数据...")
    print("运行以下命令提取测试集：")
    print("  python scripts/extract_test_data.py")

    # 评估结果收集
    summary = []

    # 评估Bicubic
    # bicubic_result = evaluate_interpolation("Bicubic", bicubic_upscale, "test_data.npz", num_samples=100)
    # summary.append(bicubic_result)

    # 评估Lanczos
    # lanczos_result = evaluate_interpolation("Lanczos", lanczos_upscale, "test_data.npz", num_samples=100)
    # summary.append(lanczos_result)

    # 保存对比结果
    # df = pd.DataFrame(summary)
    # df.to_csv('outputs/baseline_interpolation_results.csv', index=False)
    # print(f"\n结果已保存到: outputs/baseline_interpolation_results.csv")

    print("\n对比Resshift模型:")
    print("  Resshift (max_frame=80): PSNR=32.42 dB, SSIM=0.997")
    print("  期待插值方法的PSNR < 30 dB, SSIM < 0.95")
