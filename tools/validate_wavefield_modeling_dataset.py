#!/usr/bin/env python3
"""验证 Wavefield-modeling 数据集的完整性"""
import os
import numpy as np
from pathlib import Path

import sys

# 从命令行参数获取路径，或使用默认路径
DATASET_ROOT = sys.argv[1] if len(sys.argv) > 1 else "/data/Wavefield-modeling/oceannpy_vz_4x"

def main():
    print("=" * 60)
    print("Wavefield-modeling 数据集验证")
    print("=" * 60)

    if not os.path.exists(DATASET_ROOT):
        print(f"❌ 错误: 数据集目录不存在: {DATASET_ROOT}")
        print("\n请先运行:")
        print("  python tools/build_wavefield_modeling_dataset.py")
        return False

    print(f"✓ 数据集根目录: {DATASET_ROOT}\n")

    # 检查目录结构
    splits = ["train", "valid", "test"]
    resolutions = ["hr", "lr"]
    variables = ["Vz"]

    print("检查目录结构...")
    for split in splits:
        for res in resolutions:
            for var in variables:
                path = os.path.join(DATASET_ROOT, split, res, var)
                if os.path.exists(path):
                    count = len(list(Path(path).glob("*.npy")))
                    print(f"  ✓ {split}/{res}/{var}: {count} 样本")
                else:
                    print(f"  ❌ {split}/{res}/{var}: 目录不存在")

    print()

    # 统计样本数量
    print("样本数量统计...")
    total_hr = 0
    total_lr = 0
    for split in splits:
        hr_path = os.path.join(DATASET_ROOT, split, "hr", "Vz")
        lr_path = os.path.join(DATASET_ROOT, split, "lr", "Vz")

        hr_count = len(list(Path(hr_path).glob("*.npy"))) if os.path.exists(hr_path) else 0
        lr_count = len(list(Path(lr_path).glob("*.npy"))) if os.path.exists(lr_path) else 0

        total_hr += hr_count
        total_lr += lr_count

        status = "✓" if hr_count == lr_count else "❌"
        print(f"  {status} {split:6s}: HR={hr_count}, LR={lr_count}")

        if hr_count != lr_count:
            print(f"    ⚠️  警告: HR和LR样本数量不匹配!")

    print(f"\n  总计: HR={total_hr}, LR={total_lr}")

    # 检查静态变量
    print("\n检查静态变量...")
    static_files = {
        "hr": ["00_lon_rho.npy", "10_lat_rho.npy", "20_z.npy", "30_mask_rho.npy"],
        "lr": ["00_lon_rho.npy", "10_lat_rho.npy", "20_z.npy", "30_mask_rho.npy"]
    }

    for res, files in static_files.items():
        for fname in files:
            path = os.path.join(DATASET_ROOT, "static_variables", res, fname)
            if os.path.exists(path):
                arr = np.load(path)
                print(f"  ✓ {res}/{fname}: shape={arr.shape}, dtype={arr.dtype}")
            else:
                print(f"  ❌ {res}/{fname}: 文件不存在")

    # 抽样检查数据质量
    print("\n数据质量检查（抽样3个样本）...")
    train_hr_path = os.path.join(DATASET_ROOT, "train", "hr", "Vz")
    train_lr_path = os.path.join(DATASET_ROOT, "train", "lr", "Vz")

    if os.path.exists(train_hr_path) and os.path.exists(train_lr_path):
        hr_files = sorted(list(Path(train_hr_path).glob("*.npy")))[:3]
        lr_files = sorted(list(Path(train_lr_path).glob("*.npy")))[:3]

        for hr_file, lr_file in zip(hr_files, lr_files):
            hr_data = np.load(hr_file)
            lr_data = np.load(lr_file)

            print(f"\n  样本: {hr_file.name}")
            print(f"    HR: shape={hr_data.shape}, range=[{hr_data.min():.3e}, {hr_data.max():.3e}], mean={hr_data.mean():.3e}")
            print(f"    LR: shape={lr_data.shape}, range=[{lr_data.min():.3e}, {lr_data.max():.3e}], mean={lr_data.mean():.3e}")

            # 验证形状
            expected_hr_shape = (200, 148)
            expected_lr_shape = (50, 37)

            if hr_data.shape != expected_hr_shape:
                print(f"    ❌ HR形状错误: 期望{expected_hr_shape}, 实际{hr_data.shape}")
            if lr_data.shape != expected_lr_shape:
                print(f"    ❌ LR形状错误: 期望{expected_lr_shape}, 实际{lr_data.shape}")

            # 检查异常值
            if np.isnan(hr_data).any():
                print(f"    ⚠️  HR包含NaN值!")
            if np.isnan(lr_data).any():
                print(f"    ⚠️  LR包含NaN值!")
            if np.isinf(hr_data).any():
                print(f"    ⚠️  HR包含Inf值!")
            if np.isinf(lr_data).any():
                print(f"    ⚠️  LR包含Inf值!")

    # 总结
    print("\n" + "=" * 60)
    if total_hr == total_lr and total_hr > 0:
        print("✅ 数据集验证通过!")
        print(f"   总样本数: {total_hr}")
        train_count = len(list(Path(os.path.join(DATASET_ROOT, "train", "hr", "Vz")).glob("*.npy")))
        valid_count = len(list(Path(os.path.join(DATASET_ROOT, "valid", "hr", "Vz")).glob("*.npy")))
        test_count = len(list(Path(os.path.join(DATASET_ROOT, "test", "hr", "Vz")).glob("*.npy")))
        print(f"   训练/验证/测试: {train_count}/{valid_count}/{test_count}")
        print("\n可以开始训练:")
        print("  bash run_wavefield_modeling_training.sh edsr 3")
        return True
    else:
        print("❌ 数据集验证失败，请检查上述错误!")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
