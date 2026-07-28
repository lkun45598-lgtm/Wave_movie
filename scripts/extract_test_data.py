#!/usr/bin/env python3
"""从dataset中提取测试集数据用于baseline评估"""
import sys
sys.path.insert(0, 'Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked')

from utils.helper import load_config
from trainers import _trainer_dict
import numpy as np
from tqdm import tqdm
import torch

def extract_test_data(run_dir, num_samples=200):
    """提取测试集的LR和HR数据（物理空间）"""
    cfg_path = f"{run_dir}/config.yaml"

    # 加载配置
    args = load_config({"config": cfg_path})
    args["mode"] = "predict"
    args.setdefault("data", {})["predict_only"] = True
    args["train"]["distribute"] = False
    args["train"]["load_ckpt"] = False
    args["train"]["saving_path"] = run_dir
    args["train"]["cuda"] = False  # CPU模式，只需要数据
    args["train"]["device"] = 0
    args.setdefault("log", {})["log_dir"] = run_dir

    # 初始化trainer（只为了获取dataset）
    trainer_cls = _trainer_dict[args["model"]["name"]]
    trainer = trainer_cls(args)

    dataset = trainer.test_loader.dataset
    n_total = len(dataset.x)
    n = min(num_samples, n_total)

    print(f"提取测试集数据: {n}/{n_total} 样本")
    print(f"LR shape: {dataset.x.shape}")
    print(f"HR shape: {dataset.y.shape}")

    # 获取反归一化器
    norm_hr = dataset.hr_normalizer
    norm_lr = dataset.lr_normalizer

    lr_list = []
    hr_list = []

    for i in tqdm(range(n), desc="提取数据"):
        x = dataset.x[i]  # [h, w, C]
        y = dataset.y[i]  # [H, W, C]

        # 反归一化到物理空间
        if norm_hr is not None:
            y_phys = norm_hr.decode(y.unsqueeze(0)).squeeze(0)
        else:
            y_phys = y

        if norm_lr is not None:
            x_phys = norm_lr.decode(x.unsqueeze(0)).squeeze(0)
        else:
            x_phys = x

        lr_list.append(x_phys.cpu().numpy())
        hr_list.append(y_phys.cpu().numpy())

    # 转换为numpy数组
    lr_array = np.stack(lr_list, axis=0)  # [N, h, w, C]
    hr_array = np.stack(hr_list, axis=0)  # [N, H, W, C]

    print(f"\n提取完成:")
    print(f"  LR: {lr_array.shape}, range=[{lr_array.min():.4f}, {lr_array.max():.4f}]")
    print(f"  HR: {hr_array.shape}, range=[{hr_array.min():.4f}, {hr_array.max():.4f}]")

    return lr_array, hr_array

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="outputs/nz_wavefield_resshift_xyz_4x_filtered",
                        help="训练输出目录")
    parser.add_argument("--num_samples", type=int, default=200,
                        help="提取的样本数")
    parser.add_argument("--output", default="test_data.npz",
                        help="输出文件路径")
    args = parser.parse_args()

    lr_test, hr_test = extract_test_data(args.run, args.num_samples)

    # 保存为npz
    np.savez_compressed(
        args.output,
        lr_test=lr_test,
        hr_test=hr_test,
    )

    print(f"\n✅ 测试数据已保存到: {args.output}")
    print(f"   文件大小: {np.os.path.getsize(args.output) / 1024 / 1024:.1f} MB")
