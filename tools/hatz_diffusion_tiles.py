#!/usr/bin/env python3
"""逐张导出条件扩散示意图的波动场 tile(无边框、紧贴),供 PPT 替换素材。
输出目录: outputs/hatz_diffusion_tiles/
"""
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

OUT = "/data1/user/lz/wave_movie_new/outputs/hatz_diffusion_tiles"
os.makedirs(OUT, exist_ok=True)
FCMAP, V = "seismic", 1.0

d = np.load("/data1/user/lz/wave_movie_new/outputs/hatz_inspect/hatz_stacks.npz")
hr = d["hr"]
H0, W0 = 200, 148
cond = hr[30, :H0, :W0].astype(np.float32)   # 条件 T_t
x0   = hr[32, :H0, :W0].astype(np.float32)   # 目标 / 预测 T_{t+1}

def norm(a):
    s = np.percentile(np.abs(a), 99) + 1e-9
    return np.clip(a / s, -1, 1)
cond_n, x0_n = norm(cond), norm(x0)

rng = np.random.RandomState(0)
eps = gaussian_filter((rng.randn(*x0_n.shape) * 0.30).astype(np.float32), 0.7)
def diffuse(ab):
    return np.sqrt(ab) * x0_n + np.sqrt(1 - ab) * eps

tiles = {
    "00_cond_Tt":        cond_n,        # 左侧 已知第t帧条件波场
    "01_X0_clean":       x0_n,          # X_0 干净(=目标)
    "02_Xk-1_light":     diffuse(0.93), # X_{k-1} 轻度加噪
    "03_Xk_mid":         diffuse(0.55), # X_k 中度加噪
    "04_XK_noise":       diffuse(0.0), # X_K 近纯噪声
    "05_pred_Tt+1":      x0_n,          # 右侧 第t+1帧预测波场
}

def save_tile(name, img):
    fig = plt.figure(figsize=(3.0, 3.0 * H0 / W0), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.imshow(img, cmap=FCMAP, vmin=-V, vmax=V, origin="lower", aspect="auto")
    fp = f"{OUT}/{name}.png"
    fig.savefig(fp, dpi=200, bbox_inches="tight", pad_inches=0,
                facecolor="none", transparent=True)
    plt.close(fig)
    print("saved", fp)

for n, im in tiles.items():
    save_tile(n, im)
print("\n所有 tile 已导出到:", OUT)
