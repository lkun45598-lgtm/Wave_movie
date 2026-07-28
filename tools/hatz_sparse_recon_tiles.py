#!/usr/bin/env python3
"""缺失重建示意素材:连续 5 帧波动场。
- complete_f*.png : 完整波动场(右侧 stack, 重建目标)
- masked_f*.png   : 同帧的缺失观测(左侧 stack, 灰色=缺失/云缝, 缝隙露出真实波场)
缺失图案在 5 帧间缓慢漂移(像云在动)。配色 seismic, 缺失=灰。无边框, 供 PPT 堆叠。
"""
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

OUT = "/data1/user/lz/wave_movie_new/outputs/hatz_sparse_recon"
os.makedirs(OUT, exist_ok=True)
FCMAP, V = "seismic", 1.0
H0, W0 = 200, 148
FRAMES = [30, 31, 32, 33, 34]     # 连续 5 帧
GAMMA = 0.8                       # 保号对比增强(温和)
MISS_FRAC = 0.70                  # 缺失比例(≈70% 缺失, 30% 可见)
BLOB = 5.5                        # 缺失斑块尺度(越小越碎、分布越均匀)
GRAY = 0.78                       # 缺失区颜色(浅灰)

d = np.load("/data1/user/lz/wave_movie_new/outputs/hatz_inspect/hatz_stacks.npz")
hr = d["hr"]

def norm(a):
    s = np.percentile(np.abs(a), 99) + 1e-9
    v = np.clip(a / s, -1, 1)
    return np.sign(v) * np.abs(v) ** GAMMA   # 增强对比

# 缺失掩码: 平滑随机场阈值化 -> 大块不规则缝隙; 随帧漂移(云在动)
def cloud_mask(seed):
    rng = np.random.RandomState(seed)
    n = gaussian_filter(rng.randn(H0 + 40, W0 + 40).astype(np.float32), BLOB)
    off = seed % 20
    n = n[off:off + H0, off:off + W0]           # 漂移裁剪
    thr = np.quantile(n, MISS_FRAC)
    return n < thr                              # True=缺失

def save_complete(name, field):
    fig = plt.figure(figsize=(3.0, 3.0 * H0 / W0), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.imshow(field, cmap=FCMAP, vmin=-V, vmax=V, origin="lower", aspect="auto")
    fig.savefig(f"{OUT}/{name}.png", dpi=200, bbox_inches="tight",
                pad_inches=0, facecolor="none", transparent=True)
    plt.close(fig)
    print("saved", f"{OUT}/{name}.png")

def save_masked(name, field, mask):
    # 波场 + 灰色缺失遮罩(缺失处盖灰, 缝隙露真值)
    over = np.zeros((H0, W0, 4), np.float32)
    over[..., :3] = GRAY
    over[..., 3] = np.where(mask, 1.0, 0.0)
    fig = plt.figure(figsize=(3.0, 3.0 * H0 / W0), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.imshow(field, cmap=FCMAP, vmin=-V, vmax=V, origin="lower", aspect="auto")
    ax.imshow(over, origin="lower", aspect="auto")
    fig.savefig(f"{OUT}/{name}.png", dpi=200, bbox_inches="tight",
                pad_inches=0, facecolor="white")
    plt.close(fig)
    print("saved", f"{OUT}/{name}.png")

for i, f in enumerate(FRAMES, 1):
    field = norm(hr[f, :H0, :W0].astype(np.float32))
    save_complete(f"complete_{i}_f{f}", field)
    save_masked(f"masked_{i}_f{f}", field, cloud_mask(seed=100 + i))

print("\n完整场 + 缺失观测场 各 5 帧已导出到:", OUT)
