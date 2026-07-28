#!/usr/bin/env python3
"""条件扩散预测示意图 —— 波动场版(替换原图3中的海温场素材).
结构对齐参考图:左=已知第t帧条件波场; 顶行=前向扩散加噪链 X_0->X_K;
反向采样条件去噪 X_K->X_0; 右=第t+1帧预测波场. 配色 house 风格 seismic.
"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.ndimage import gaussian_filter

# ---- 中文字体 ----
FP = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
fm.fontManager.addfont(FP)
CN = fm.FontProperties(fname=FP)
plt.rcParams["axes.unicode_minus"] = False

# ---- 数据: 取中期窗口两帧清晰波场 ----
d = np.load("/data1/user/lz/wave_movie_new/outputs/hatz_inspect/hatz_stacks.npz")
hr = d["hr"]                              # (100,201,151)
H0, W0 = 200, 148
cond = hr[30, :H0, :W0].astype(np.float32)   # 第t帧 条件
x0   = hr[32, :H0, :W0].astype(np.float32)   # 第t+1帧 目标(X_0)

# 归一化到 ~单位尺度, 便于按 alpha_bar 加噪
def norm(a):
    s = np.percentile(np.abs(a), 99) + 1e-9
    return np.clip(a / s, -1, 1)
cond_n, x0_n = norm(cond), norm(x0)

# ---- 前向扩散: x_k = sqrt(ab)*x0 + sqrt(1-ab)*eps ----
rng = np.random.RandomState(0)
eps = gaussian_filter((rng.randn(*x0_n.shape) * 0.30).astype(np.float32), 0.7)
def diffuse(ab):
    return np.sqrt(ab) * x0_n + np.sqrt(1 - ab) * eps
# 顶行 左->右 : X_K(纯噪) ... X_k ... X_{k-1} ... X_0(干净)
tiles = [
    ("$X_K$",     diffuse(0.0)),
    ("$X_k$",     diffuse(0.55)),
    ("$X_{k-1}$", diffuse(0.93)),
    ("$X_0$",     x0_n.copy()),
]

V = 1.0
FCMAP = "seismic"

fig = plt.figure(figsize=(16, 6.2), dpi=140)
bg = fig.add_axes([0, 0, 1, 1]); bg.axis("off"); bg.set_xlim(0, 1); bg.set_ylim(0, 1)

# 大圆角框
box = FancyBboxPatch((0.205, 0.135), 0.63, 0.80,
                     boxstyle="round,pad=0.006,rounding_size=0.03",
                     linewidth=1.6, edgecolor="#4a4a4a", facecolor="#fbfbfb", zorder=0)
bg.add_patch(box)

def add_tile(x, y, w, h, img, title, vmax=V, cmap=FCMAP):
    ax = fig.add_axes([x, y, w, h])
    ax.imshow(img, cmap=cmap, vmin=-vmax, vmax=vmax, origin="lower", aspect="auto")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor("#333"); s.set_linewidth(0.9)
    if title:
        ax.set_title(title, fontsize=13, pad=3)
    return ax

# 顶行四个 tile
tw, th, ty = 0.115, 0.30, 0.50
xs = [0.235, 0.40, 0.565, 0.705]
for (lab, img), x in zip(tiles, xs):
    add_tile(x, ty, tw, th, img, lab)

# tile 之间的 ⇌ 与 …
mids = [(xs[i] + tw + xs[i + 1]) / 2 for i in range(3)]
bg.text(mids[0], ty + th / 2, r"$\rightleftharpoons$", ha="center", va="center", fontsize=22)
bg.text(mids[1], ty + th / 2, r"$\cdots\ \rightleftharpoons$", ha="center", va="center", fontsize=18)
bg.text(mids[2], ty + th / 2, r"$\rightleftharpoons$", ha="center", va="center", fontsize=22)
# 转移概率标注
bg.text(mids[2], ty + th + 0.02, r"$p(X_{k-1}|X_k)$", color="#c0392b", ha="center", fontsize=11)
bg.text(mids[2], ty - 0.05, r"$q_\phi(X_k|X_{k-1},\widehat{T}_t)$", color="#c0392b", ha="center", fontsize=10)

# 顶部/底部 大箭头 + 标题
bg.add_patch(FancyArrowPatch((0.815, 0.905), (0.235, 0.905), arrowstyle="-|>",
             mutation_scale=22, color="#8e1b1b", linewidth=2.2))
bg.text(0.52, 0.945, "前向扩散：逐步加噪「破坏」", fontproperties=CN, fontsize=15,
        ha="center", va="center", color="#333")
bg.add_patch(FancyArrowPatch((0.235, 0.175), (0.815, 0.175), arrowstyle="-|>",
             mutation_scale=22, color="#8e1b1b", linewidth=2.2))
bg.text(0.52, 0.16, "反向采样：条件去噪「重建」", fontproperties=CN, fontsize=15,
        ha="center", va="center", color="#333")

# 中部 引导项 (条件扩散: 数据/物理一致性)
bg.text(0.40, 0.36, "条件引导：", fontproperties=CN, fontsize=12, color="#1f4e79", ha="left")
bg.text(0.40, 0.31, r"数据一致性  $r_{data}(\widehat{T}_t)$", fontproperties=CN,
        fontsize=11, color="#1f4e79", ha="left")
bg.text(0.40, 0.26, r"物理一致性  $r_{Physics}$", fontproperties=CN,
        fontsize=11, color="#1f4e79", ha="left")
# 潜在轨迹(简化橙色带 + 虚线箭头)
bg.add_patch(plt.Rectangle((0.235, 0.285), 0.58, 0.045, color="#f0a030", alpha=0.28, zorder=0))
bg.add_patch(FancyArrowPatch((0.30, 0.307), (0.75, 0.307), arrowstyle="-|>",
             mutation_scale=14, color="#2a6ebd", linewidth=1.6, linestyle=(0, (4, 3))))

# 左侧: 已知第t帧条件波场
add_tile(0.035, 0.42, 0.135, 0.36, cond_n, None)
bg.text(0.102, 0.395, "已知第 $t$ 帧\n条件波场 $\\widehat{T}_t$", fontproperties=CN,
        fontsize=12, ha="center", va="top")
bg.add_patch(FancyArrowPatch((0.175, 0.60), (0.232, 0.60), arrowstyle="-|>",
             mutation_scale=16, color="#333", linewidth=1.5))

# 右侧: 第t+1帧预测波场
add_tile(0.855, 0.42, 0.135, 0.36, x0_n, None)
bg.text(0.922, 0.395, "第 $t{+}1$ 帧\n预测波场 $\\widehat{T}_{t+1}$", fontproperties=CN,
        fontsize=12, ha="center", va="top")
bg.add_patch(FancyArrowPatch((0.808, 0.60), (0.852, 0.60), arrowstyle="-|>",
             mutation_scale=16, color="#333", linewidth=1.5))

cap = ("图 $3$　以强震动波场为例的条件扩散预测示意图。"
       "给定地震发生初期已触发的波场，通过前向加噪与条件反向去噪，预测下一时刻波场。")
bg.text(0.5, 0.045, cap, fontproperties=CN, fontsize=12.5, ha="center", va="center", color="#111")

OUT = "/data1/user/lz/wave_movie_new/outputs/hatz_diffusion_schematic.png"
plt.savefig(OUT, dpi=140, bbox_inches="tight", facecolor="white")
print("saved", OUT)
