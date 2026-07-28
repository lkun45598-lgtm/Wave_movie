#!/usr/bin/env python3
"""量化分析原始AVS数据前几帧的HR/LR幅值，找出瞬态/异常帧的分界点。
直接读原始 .dat，避免数据集处理的干扰。"""
import glob
import os
import numpy as np

HR_DIR = "/data/Wavefield-modeling/细网格-6901核时"
LR_DIR = "/data/Wavefield-modeling/粗网格-419核时"
# 检查几个不同震源，看规律是否一致
SOURCES = ["S1.ABAZ", "S1.HATZ", "S1.NZ22", "S1.R14"]
COMPONENT = "Z"
N_FRAMES = 15  # 只看前15帧


def frame_stats(path):
    a = np.loadtxt(path)
    z = a[:, 2]
    absmax = np.max(np.abs(z))
    rms = np.sqrt(np.mean(z ** 2))
    return absmax, rms


def main():
    for src in SOURCES:
        hr_files = sorted(glob.glob(os.path.join(HR_DIR, src, COMPONENT, "AVS_movie_*.dat")))[:N_FRAMES]
        lr_files = sorted(glob.glob(os.path.join(LR_DIR, src, COMPONENT, "AVS_movie_*.dat")))[:N_FRAMES]
        if not hr_files or not lr_files:
            print(f"{src}: 缺数据"); continue

        print(f"\n{'='*70}")
        print(f"震源 {src}  分量 {COMPONENT}  (前{N_FRAMES}帧)")
        print(f"{'='*70}")
        print(f"{'帧':>4} | {'HR_absmax':>12} {'HR_rms':>12} | {'LR_absmax':>12} {'LR_rms':>12} | {'LR/HR_rms':>9}")
        print("-" * 70)
        for k in range(min(len(hr_files), len(lr_files))):
            fnum = int(os.path.basename(hr_files[k]).split("_")[-1].split(".")[0])
            h_absmax, h_rms = frame_stats(hr_files[k])
            l_absmax, l_rms = frame_stats(lr_files[k])
            ratio = l_rms / h_rms if h_rms > 0 else float("inf")
            flag = ""
            if h_rms < 1e-10:
                flag = " <- HR近似为0(瞬态)"
            elif ratio > 5 or ratio < 0.2:
                flag = f" <- 幅值失配({ratio:.1f}x)"
            print(f"{fnum:>4} | {h_absmax:>12.3e} {h_rms:>12.3e} | {l_absmax:>12.3e} {l_rms:>12.3e} | {ratio:>9.2f}{flag}")


if __name__ == "__main__":
    main()
