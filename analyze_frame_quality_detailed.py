#!/usr/bin/env python3
"""
详细分析不同帧范围的质量分布，帮助决定最佳max_frame cutoff
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 读取物理空间指标
df = pd.read_csv('outputs/nz_wavefield_resshift_xyz_4x_filtered/testset_metrics.csv')

# 提取帧号
def extract_frame(filename):
    import re
    match = re.search(r'_(\d+)', filename)
    return int(match.group(1)) if match else None

df['frame'] = df['filename'].apply(extract_frame)

# 重塑数据：从宽格式转为长格式，只保留Vy通道
df_vy = df[['filename', 'frame', 'Vy_psnr', 'Vy_ssim']].copy()
df_vy.columns = ['filename', 'frame', 'PSNR', 'SSIM']

print("=" * 80)
print("详细帧质量分析 - Vy通道")
print("=" * 80)

# 分析不同cutoff点的效果
cutoff_points = [30, 40, 50, 60, 70, 80]

results = []
for cutoff in cutoff_points:
    subset = df_vy[df_vy['frame'] < cutoff]
    n = len(subset)
    if n > 0:
        mean_ssim = subset['SSIM'].mean()
        std_ssim = subset['SSIM'].std()
        mean_psnr = subset['PSNR'].mean()
        q25_ssim = subset['SSIM'].quantile(0.25)
        median_ssim = subset['SSIM'].median()
        q75_ssim = subset['SSIM'].quantile(0.75)
        low_quality = (subset['SSIM'] < 0.7).sum()
        low_quality_pct = low_quality / n * 100

        results.append({
            'cutoff': cutoff,
            'n_samples': n,
            'mean_ssim': mean_ssim,
            'std_ssim': std_ssim,
            'median_ssim': median_ssim,
            'q25_ssim': q25_ssim,
            'q75_ssim': q75_ssim,
            'mean_psnr': mean_psnr,
            'low_quality_count': low_quality,
            'low_quality_pct': low_quality_pct
        })

results_df = pd.DataFrame(results)

print("\n不同cutoff点的质量对比:")
print("-" * 80)
print(f"{'Cutoff':<8} {'样本数':<8} {'平均SSIM':<12} {'中位SSIM':<12} {'平均PSNR':<12} {'低质量%':<10}")
print("-" * 80)
for _, row in results_df.iterrows():
    print(f"{row['cutoff']:<8} {row['n_samples']:<8} "
          f"{row['mean_ssim']:<12.4f} {row['median_ssim']:<12.4f} "
          f"{row['mean_psnr']:<12.2f} {row['low_quality_pct']:<10.1f}%")

# 找最佳cutoff（最高SSIM，且低质量样本<15%）
candidates = results_df[results_df['low_quality_pct'] < 15.0]
if len(candidates) > 0:
    best_idx = candidates['mean_ssim'].idxmax()
    best_cutoff = results_df.loc[best_idx, 'cutoff']

    print("\n" + "=" * 80)
    print(f"推荐cutoff: {best_cutoff} 帧")
    print(f"  - 平均SSIM: {results_df.loc[best_idx, 'mean_ssim']:.4f}")
    print(f"  - 平均PSNR: {results_df.loc[best_idx, 'mean_psnr']:.2f} dB")
    print(f"  - 样本数: {results_df.loc[best_idx, 'n_samples']}")
    print(f"  - 低质量样本: {results_df.loc[best_idx, 'low_quality_pct']:.1f}%")
    print("=" * 80)
else:
    print("\n" + "=" * 80)
    print("警告: 所有cutoff点的低质量样本都超过15%")
    print("=" * 80)

# 可视化：SSIM vs 帧号散点图
plt.figure(figsize=(14, 10))

# 子图1: SSIM vs 帧号
plt.subplot(3, 1, 1)
plt.scatter(df_vy['frame'], df_vy['SSIM'], alpha=0.5, s=20)
plt.axhline(y=0.7, color='r', linestyle='--', label='低质量阈值 (0.7)')
for cutoff in cutoff_points:
    plt.axvline(x=cutoff, color='gray', linestyle=':', alpha=0.5)
plt.xlabel('帧号')
plt.ylabel('SSIM')
plt.title('SSIM vs 帧号 (Vy通道)')
plt.legend()
plt.grid(True, alpha=0.3)

# 子图2: 每10帧的平均SSIM
plt.subplot(3, 1, 2)
df_vy['frame_bin'] = (df_vy['frame'] // 10) * 10
binned_stats = df_vy.groupby('frame_bin')['SSIM'].agg(['mean', 'std', 'count'])
x = binned_stats.index
y = binned_stats['mean']
yerr = binned_stats['std']
plt.errorbar(x, y, yerr=yerr, marker='o', capsize=5, capthick=2)
plt.axhline(y=0.7, color='r', linestyle='--', label='低质量阈值')
plt.xlabel('帧号区间 (每10帧)')
plt.ylabel('平均SSIM ± std')
plt.title('分段平均SSIM (Vy通道)')
plt.legend()
plt.grid(True, alpha=0.3)

# 子图3: 不同cutoff的SSIM分布对比
plt.subplot(3, 1, 3)
cutoff_compare = [40, 50, 60, 80]
data_for_box = []
labels_for_box = []
for cutoff in cutoff_compare:
    subset = df_vy[df_vy['frame'] < cutoff]['SSIM']
    data_for_box.append(subset)
    labels_for_box.append(f'<{cutoff}帧')

plt.boxplot(data_for_box, labels=labels_for_box)
plt.axhline(y=0.7, color='r', linestyle='--', label='低质量阈值')
plt.ylabel('SSIM')
plt.title('不同cutoff的SSIM分布对比 (Vy通道)')
plt.legend()
plt.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('outputs/frame_quality_analysis.png', dpi=150, bbox_inches='tight')
print("\n图表已保存: outputs/frame_quality_analysis.png")

# 按帧号分组统计
print("\n" + "=" * 80)
print("每10帧的详细统计:")
print("-" * 80)
print(f"{'帧范围':<15} {'样本数':<8} {'平均SSIM':<12} {'std':<10} {'低质量%':<10}")
print("-" * 80)
for frame_bin in sorted(df_vy['frame_bin'].unique()):
    subset = df_vy[df_vy['frame_bin'] == frame_bin]
    n = len(subset)
    mean_ssim = subset['SSIM'].mean()
    std_ssim = subset['SSIM'].std()
    low_q_pct = (subset['SSIM'] < 0.7).sum() / n * 100
    print(f"{frame_bin:>3}-{frame_bin+9:<9} {n:<8} {mean_ssim:<12.4f} {std_ssim:<10.4f} {low_q_pct:<10.1f}%")
