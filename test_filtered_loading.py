#!/usr/bin/env python3
"""测试过滤数据加载"""
import sys
import time
sys.path.insert(0, 'Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked')

from datasets import OceanNPYDataset

data_args = {
    'dataset_root': '/data/Wavefield-modeling/nz_wavefield_xyz_4x_full',
    'dyn_vars': ['Vx', 'Vy', 'Vz'],
    'normalize': True,
    'normalizer_type': 'PGN',
    'max_frame': 80,
    'patch_size': 64,
    'train_batchsize': 96,
    'eval_batchsize': 128,
    'temporal_window': 1,
}

print("=" * 60)
print("测试过滤数据加载 (max_frame=80)")
print("=" * 60)

start = time.time()
try:
    dataset = OceanNPYDataset(data_args)
    elapsed = time.time() - start

    print(f"\n✅ 数据加载成功! 耗时: {elapsed:.1f}s")
    print(f"\nTrain: {dataset.train_data[0].shape}")
    print(f"Valid: {dataset.valid_data[0].shape}")
    print(f"Test:  {dataset.test_data[0].shape}")

    # 检查是否真的过滤了
    print(f"\n文件名示例 (前5个):")
    for i, fn in enumerate(dataset.train_filenames[:5]):
        print(f"  {fn}")

    print(f"\n文件名示例 (后5个):")
    for i, fn in enumerate(dataset.train_filenames[-5:]):
        print(f"  {fn}")

except Exception as e:
    elapsed = time.time() - start
    print(f"\n❌ 数据加载失败! 耗时: {elapsed:.1f}s")
    print(f"错误: {e}")
    import traceback
    traceback.print_exc()
