#!/usr/bin/env python3
"""
公平对比：在相同的0-69帧测试集上对比两个模型
"""

import pandas as pd
import numpy as np
import re

def extract_frame(filename):
    match = re.search(r'_(\d+)', filename)
    return int(match.group(1)) if match else None

# 读取两个模型的物理空间指标
df_80 = pd.read_csv('outputs/nz_wavefield_resshift_xyz_4x_filtered/testset_metrics.csv')
df_80['frame'] = df_80['filename'].apply(extract_frame)

# 只保留0-69帧（公平对比范围）
df_80_fair = df_80[df_80['frame'] < 70].copy()

print("=" * 80)
print("公平对比：两个模型在相同的0-69帧测试集上的表现")
print("=" * 80)

print(f"\nmax_frame=80 模型在0-69帧测试集上的表现：")
print(f"  样本数: {len(df_80_fair)}")
print(f"  Vx: PSNR={df_80_fair['Vx_psnr'].mean():.2f} SSIM={df_80_fair['Vx_ssim'].mean():.4f}")
print(f"  Vy: PSNR={df_80_fair['Vy_psnr'].mean():.2f} SSIM={df_80_fair['Vy_ssim'].mean():.4f}")
print(f"  Vz: PSNR={df_80_fair['Vz_psnr'].mean():.2f} SSIM={df_80_fair['Vz_ssim'].mean():.4f}")

# 等max_frame=70的物理空间评估完成后，可以添加对比
print(f"\nmax_frame=70 模型的物理空间评估尚未完成")
print(f"完成后将在0-69帧测试集上进行相同评估")

print("\n" + "=" * 80)
print("预期分析：")
print("=" * 80)
print("如果 max_frame=70 在0-69帧上表现更好 → 说明过滤策略有效")
print("如果 max_frame=80 在0-69帧上表现更好 → 说明更多训练数据胜过质量过滤")
print("=" * 80)

# 另外统计70-79帧的表现
df_80_late = df_80[(df_80['frame'] >= 70) & (df_80['frame'] < 80)].copy()
print(f"\nmax_frame=80 模型在70-79帧（低质量帧）上的表现：")
print(f"  样本数: {len(df_80_late)}")
print(f"  Vy: PSNR={df_80_late['Vy_psnr'].mean():.2f} SSIM={df_80_late['Vy_ssim'].mean():.4f}")
print(f"  → 这些低质量帧拖累了整体指标")
