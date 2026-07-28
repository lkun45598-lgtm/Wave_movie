#!/usr/bin/env python3
"""
检查帧间隔和时间信息
"""

import numpy as np
import os
from glob import glob

# 找一个台站的所有帧（在Vy目录下）
station_files = sorted(glob('/data/Wavefield-modeling/nz_wavefield_xyz_4x_full/train/hr/Vy/S1.ABAZ_*.npy'))

# 提取帧号
frame_numbers = []
for f in station_files:
    basename = os.path.basename(f)
    frame_num = int(basename.split('_')[1].split('.')[0])
    frame_numbers.append(frame_num)

frame_numbers = sorted(set(frame_numbers))

print("=" * 80)
print("ABAZ台站帧信息")
print("=" * 80)
print(f"帧数: {len(frame_numbers)}")
print(f"帧号范围: {min(frame_numbers)} - {max(frame_numbers)}")
print(f"\n前20个帧号: {frame_numbers[:20]}")

# 计算帧间隔
intervals = [frame_numbers[i+1] - frame_numbers[i] for i in range(len(frame_numbers)-1)]
print(f"\n帧间隔统计:")
print(f"  - 最小间隔: {min(intervals)}")
print(f"  - 最大间隔: {max(intervals)}")
print(f"  - 平均间隔: {np.mean(intervals):.2f}")
print(f"  - 中位间隔: {np.median(intervals):.0f}")

# 查看是否有元数据文件包含时间信息
print("\n" + "=" * 80)
print("检查是否有元数据文件...")
print("=" * 80)

# 尝试读取一个NPY文件看看是否有时间信息
sample_file = station_files[0]
data = np.load(sample_file)
print(f"样本文件: {os.path.basename(sample_file)}")
print(f"数据shape: {data.shape}")
print(f"数据dtype: {data.dtype}")

# 查找可能的元数据文件
metadata_patterns = [
    '/data/Wavefield-modeling/nz_wavefield_xyz_4x_full/*.yaml',
    '/data/Wavefield-modeling/nz_wavefield_xyz_4x_full/*.txt',
    '/data/Wavefield-modeling/nz_wavefield_xyz_4x_full/*.json',
    '/data/Wavefield-modeling/nz_wavefield_xyz_4x_full/README*',
]

print("\n查找元数据文件:")
for pattern in metadata_patterns:
    files = glob(pattern)
    if files:
        for f in files:
            print(f"  找到: {f}")
