#!/usr/bin/env python3
"""可视化 ResShift 测试集推理结果: LR输入 / SR重建 / HR真值 / 误差
每个样本一张图，XYZ三通道各一行"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else \
    "/data1/user/lz/wave_movie_new/outputs/nz_wavefield_resshift_xyz_4x_20260721_035854"
NPZ = os.path.join(OUT_DIR, "test_samples.npz")


def upsample_nn(lr, hr_shape):
    fh, fw = hr_shape[0] / lr.shape[0], hr_shape[1] / lr.shape[1]
    ih = (np.arange(hr_shape[0]) / fh).astype(int).clip(0, lr.shape[0] - 1)
    iw = (np.arange(hr_shape[1]) / fw).astype(int).clip(0, lr.shape[1] - 1)
    return lr[np.ix_(ih, iw)]


def psnr(sr, hr):
    mse = np.mean((sr - hr) ** 2)
    rng = hr.max() - hr.min()
    return 20 * np.log10(rng / np.sqrt(mse)) if mse > 0 and rng > 0 else float("inf")


def main():
    d = np.load(NPZ, allow_pickle=True)
    lr, sr, hr = d["lr"], d["sr"], d["hr"]
    dyn_vars = [str(v) for v in d["dyn_vars"]]
    fname = str(d["filename"])
    n = lr.shape[0]

    for s in range(n):
        ncomp = len(dyn_vars)
        fig, axes = plt.subplots(ncomp, 4, figsize=(14, 3.2 * ncomp))
        if ncomp == 1:
            axes = axes[None, :]

        for c, comp in enumerate(dyn_vars):
            hr_c = hr[s, :, :, c]
            sr_c = sr[s, :, :, c]
            lr_c = upsample_nn(lr[s, :, :, c], hr_c.shape)
            err = sr_c - hr_c

            vmax = np.percentile(np.abs(hr_c), 99) or 1e-6
            fkw = dict(cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            ekw = dict(cmap="RdBu_r", vmin=-vmax * 0.3, vmax=vmax * 0.3)

            p = psnr(sr_c, hr_c)

            im0 = axes[c, 0].imshow(lr_c, **fkw)
            axes[c, 1].imshow(sr_c, **fkw)
            axes[c, 2].imshow(hr_c, **fkw)
            im3 = axes[c, 3].imshow(err, **ekw)

            axes[c, 0].set_ylabel(comp, fontsize=12, fontweight="bold")
            if c == 0:
                axes[c, 0].set_title("LR input (nearest-up)")
                axes[c, 1].set_title("SR reconstruction")
                axes[c, 2].set_title("HR ground truth")
                axes[c, 3].set_title("Error (SR - HR)")
            axes[c, 1].text(0.5, -0.08, f"PSNR={p:.2f} dB", transform=axes[c, 1].transAxes,
                            ha="center", fontsize=9, color="darkred")
            for ax in axes[c]:
                ax.set_xticks([]); ax.set_yticks([])
            plt.colorbar(im0, ax=axes[c, 2], fraction=0.046, pad=0.04)
            plt.colorbar(im3, ax=axes[c, 3], fraction=0.046, pad=0.04)

        plt.suptitle(f"ResShift 4x SR inference — sample {s+1}: {fname if n==1 else ''}",
                     fontsize=13)
        plt.tight_layout()
        out_png = os.path.join(OUT_DIR, f"inference_sample_{s+1}.png")
        plt.savefig(out_png, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"已保存: {out_png}")

        # 打印该样本各通道指标
        for c, comp in enumerate(dyn_vars):
            hr_c, sr_c = hr[s, :, :, c], sr[s, :, :, c]
            print(f"  样本{s+1} {comp}: PSNR={psnr(sr_c,hr_c):.2f}dB  "
                  f"RMSE={np.sqrt(np.mean((sr_c-hr_c)**2)):.3e}  "
                  f"HR范围[{hr_c.min():.2e},{hr_c.max():.2e}]")


if __name__ == "__main__":
    main()
