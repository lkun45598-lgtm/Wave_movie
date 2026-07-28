#!/usr/bin/env python3
"""可视化 NZ 波场数据集的 HR/LR 样本对（XYZ三通道）"""
import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/data/Wavefield-modeling/nz_wavefield_xyz_4x_full"
OUT = "/data1/user/lz/wave_movie_new/outputs/nz_wavefield_viz.png"
N_SAMPLES = 4  # 展示几个样本
COMPONENTS = ["Vx", "Vy", "Vz"]


def upsample_nn(lr, hr_shape):
    """最近邻放大LR到HR尺寸，仅用于并排显示"""
    fh = hr_shape[0] / lr.shape[0]
    fw = hr_shape[1] / lr.shape[1]
    idx_h = (np.arange(hr_shape[0]) / fh).astype(int).clip(0, lr.shape[0] - 1)
    idx_w = (np.arange(hr_shape[1]) / fw).astype(int).clip(0, lr.shape[1] - 1)
    return lr[np.ix_(idx_h, idx_w)]


def main():
    # 从 train/hr/Vz 取样本文件名
    vz_files = sorted(glob.glob(os.path.join(ROOT, "train", "hr", "Vz", "*.npy")))
    if not vz_files:
        print("未找到样本")
        return

    # 均匀挑选N个样本
    step = max(1, len(vz_files) // N_SAMPLES)
    picked = vz_files[::step][:N_SAMPLES]

    # 每个样本一行，每列: Vx-LR, Vx-HR, Vy-LR, Vy-HR, Vz-LR, Vz-HR
    ncols = len(COMPONENTS) * 2
    fig, axes = plt.subplots(N_SAMPLES, ncols, figsize=(ncols * 2.2, N_SAMPLES * 2.4))
    if N_SAMPLES == 1:
        axes = axes[None, :]

    for r, vz_path in enumerate(picked):
        stem = os.path.basename(vz_path)
        for c, comp in enumerate(COMPONENTS):
            hr = np.load(os.path.join(ROOT, "train", "hr", comp, stem))
            lr = np.load(os.path.join(ROOT, "train", "lr", comp, stem))
            lr_up = upsample_nn(lr, hr.shape)

            # 用HR的robust范围统一色标
            vmax = np.percentile(np.abs(hr), 99)
            vmax = vmax if vmax > 0 else 1e-6
            kw = dict(cmap="RdBu_r", vmin=-vmax, vmax=vmax)

            ax_lr = axes[r, c * 2]
            ax_hr = axes[r, c * 2 + 1]
            ax_lr.imshow(lr_up, **kw)
            ax_hr.imshow(hr, **kw)
            ax_lr.set_xticks([]); ax_lr.set_yticks([])
            ax_hr.set_xticks([]); ax_hr.set_yticks([])
            if r == 0:
                ax_lr.set_title(f"{comp} LR(50x37)", fontsize=9)
                ax_hr.set_title(f"{comp} HR(200x148)", fontsize=9)
        axes[r, 0].set_ylabel(stem.replace(".npy", ""), fontsize=7)

    plt.suptitle("NZ Wavefield SR Dataset: LR (nearest-up) vs HR, XYZ channels", fontsize=12)
    plt.tight_layout()
    plt.savefig(OUT, dpi=110, bbox_inches="tight")
    print(f"已保存: {OUT}")

    # 打印一些统计
    print("\n样本统计:")
    for vz_path in picked:
        stem = os.path.basename(vz_path)
        line = [stem.replace(".npy", "")]
        for comp in COMPONENTS:
            hr = np.load(os.path.join(ROOT, "train", "hr", comp, stem))
            lr = np.load(os.path.join(ROOT, "train", "lr", comp, stem))
            line.append(f"{comp}: HR[{hr.min():.2e},{hr.max():.2e}] LR[{lr.min():.2e},{lr.max():.2e}]")
        print("  " + " | ".join(line))


if __name__ == "__main__":
    main()
