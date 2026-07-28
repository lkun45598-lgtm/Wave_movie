#!/usr/bin/env python3
"""连续帧序列效果图:原始LR / LR(bicubic上采样) / ResShift SR / HR(truth) / |error|
每个通道一张图,行=面板类型,列=连续帧。列标题标注波场相关系数 wave-c。

复用训练器基础设施,输入为临时数据集根(test 只含目标连续帧)。
用法:
  python viz_nz_resshift_sequence.py --run <训练输出目录> \
      --data-root <临时数据集根(test=连续帧)> --tag hatz_30_36
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import zoom
import torch

TRAIN_DIR = "/data1/user/lz/wave_movie_new/Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked"
sys.path.insert(0, TRAIN_DIR)
from utils.helper import load_config, set_seed  # noqa: E402
from trainers import _trainer_dict  # noqa: E402
# 复用批量重建
sys.path.insert(0, "/data1/user/lz/wave_movie_new/tools")
from eval_viz_nz_resshift_full import (  # noqa: E402
    reconstruct_full_nopatch, reconstruct_multi, psnr, ssim,
)


def wave_c(a, b):
    a, b = a.ravel(), b.ravel()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data-root", required=True, help="临时数据集根(test=连续帧)")
    ap.add_argument("--tag", default="sequence")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--recon", choices=["patch", "nopatch"], default="patch",
                    help="patch=切patch重建(重叠+余弦窗融合,细节更好); nopatch=整图重建")
    a = ap.parse_args()

    run = os.path.abspath(a.run)
    cfg, ckpt = os.path.join(run, "config.yaml"), os.path.join(run, "best_model.pth")
    outdir = a.outdir or os.path.join(run, "sequences")
    os.makedirs(outdir, exist_ok=True)

    args = load_config({"config": cfg})
    args["mode"] = "predict"
    args["data"]["dataset_root"] = os.path.abspath(a.data_root)
    args["data"]["predict_only"] = True
    args["train"].update(distribute=False, load_ckpt=False, saving_path=run, cuda=True, device=0)
    args.setdefault("log", {})["log_dir"] = run
    set_seed(args["train"].get("seed", 42))

    trainer = _trainer_dict[args["model"]["name"]](args)
    trainer.load_model(ckpt)
    trainer.model.eval()
    if hasattr(trainer, "base_diffusion"):
        _orig = trainer.base_diffusion.p_sample_loop
        trainer.base_diffusion.p_sample_loop = \
            lambda *aa, **kw: _orig(*aa, **{**kw, "progress": False})

    ds = trainer.test_loader.dataset
    dyn = [str(v) for v in (ds.dyn_vars if ds.dyn_vars is not None else [])]
    n = len(ds.x)
    fnames = [ds.filenames[i] if ds.filenames is not None else f"s{i}" for i in range(n)]
    print(f"[seq] frames={n} chans={dyn} files={fnames}", flush=True)

    # 重建全部帧: patch=切patch(重叠+余弦窗融合,无接缝且细节更好) / nopatch=整图
    if a.recon == "patch":
        print("[seq] 使用切patch重建(重叠步进+余弦窗融合)", flush=True)
        results = reconstruct_multi(trainer, list(range(n)))       # [(sr,hr),...] 物理值
    else:
        print("[seq] 使用整图重建(nopatch)", flush=True)
        results = reconstruct_full_nopatch(trainer, list(range(n)))
    srs = [r[0] for r in results]
    hrs = [r[1] for r in results]
    # LR 物理值(反归一化)
    nl = trainer.normalizer.get('lr') if isinstance(trainer.normalizer, dict) else trainer.normalizer
    lrs = []
    for i in range(n):
        x = ds.x[i]
        lr = nl.decode(x.unsqueeze(0)).squeeze(0).numpy() if nl is not None else x.numpy()
        lrs.append(lr)

    # 帧标签: 从文件名提取帧号
    def frame_no(fn):
        base = os.path.basename(str(fn)).replace(".npy", "")
        return base.split("_")[-1].lstrip("0") or "0"
    labels = [frame_no(f) for f in fnames]

    _plot_all_channels(outdir, a.tag, dyn, labels, lrs, srs, hrs)


def _plot_all_channels(outdir, tag, dyn, labels, lrs, srs, hrs):
    n = len(labels)
    for c, comp in enumerate(dyn):
        # 指标汇总打印
        print(f"\n[metrics] === {comp} ===", flush=True)
        print(f"[metrics] {'frame':>6} {'PSNR(dB)':>9} {'SSIM':>7} {'wave-c':>7}", flush=True)
        ps_all, ss_all, wc_all = [], [], []
        for i in range(n):
            SRc, HRc = srs[i][..., c], hrs[i][..., c]
            pv, sv, wv = psnr(SRc, HRc), ssim(SRc, HRc), wave_c(SRc, HRc)
            ps_all.append(pv); ss_all.append(sv); wc_all.append(wv)
            print(f"[metrics] {labels[i]:>6} {pv:>9.2f} {sv:>7.3f} {wv:>7.3f}", flush=True)
        print(f"[metrics] {'MEAN':>6} {np.mean(ps_all):>9.2f} "
              f"{np.mean(ss_all):>7.3f} {np.mean(wc_all):>7.3f}", flush=True)

        fig, ax = plt.subplots(5, n, figsize=(2.1 * n + 1.2, 10.5))
        if n == 1:
            ax = ax[:, None]
        # 统一色标: SR/HR 共用 HR 的 99 分位
        allhr = np.concatenate([hrs[i][..., c].ravel() for i in range(n)])
        v = np.percentile(np.abs(allhr), 99) or 1e-6
        # LR 物理幅度与 HR 差一个量级(粗分辨率),用自己的 99 分位,否则会饱和成噪点
        alllr = np.concatenate([lrs[i][..., c].ravel() for i in range(n)])
        vlr = np.percentile(np.abs(alllr), 99) or 1e-6
        allerr = np.concatenate([np.abs(srs[i][..., c] - hrs[i][..., c]).ravel()
                                 for i in range(n)])
        ev = np.percentile(allerr, 99) or 1e-6

        for i in range(n):
            HR = hrs[i][..., c]
            SR = srs[i][..., c]
            LR = lrs[i][..., c]
            LRu = zoom(LR, (HR.shape[0] / LR.shape[0], HR.shape[1] / LR.shape[1]), order=3)
            err = np.abs(SR - HR)
            c_val = wave_c(SR, HR)
            p_val = psnr(SR, HR)
            s_val = ssim(SR, HR)

            # 第0行=原始LR(50×37粗网格,nearest不插值,看真实块状);第1行=LR bicubic上采样
            rows = [(LR, "seismic", -vlr, vlr, "nearest"),
                    (LRu, "seismic", -vlr, vlr, "antialiased"),
                    (SR, "seismic", -v, v, "antialiased"),
                    (HR, "seismic", -v, v, "antialiased"),
                    (err, "afmhot", 0, ev, "antialiased")]
            for r, (img, cm, lo, hi, interp) in enumerate(rows):
                im = ax[r, i].imshow(img, cmap=cm, vmin=lo, vmax=hi,
                                     origin="lower", interpolation=interp)
                ax[r, i].set_xticks([]); ax[r, i].set_yticks([])
                # SR 行下方标注 PSNR/SSIM
                if r == 2:
                    ax[r, i].set_xlabel(f"PSNR={p_val:.1f}dB\nSSIM={s_val:.3f}",
                                        fontsize=8)
                if r == 0:
                    ax[r, i].set_title(f"frame {labels[i]}\nwave-c={c_val:.2f}", fontsize=10)

        row_labels = ["LR raw (50x37)", "LR (bicubic up)", "ResShift SR",
                      "HR (truth)", "|error|"]
        for r, rl in enumerate(row_labels):
            ax[r, 0].set_ylabel(rl, fontsize=11)
        # colorbars: LR(原始+上采样)共用一个,SR/HR 共用,误差单独
        fig.colorbar(ax[0, -1].images[0], ax=ax[0:2, -1], fraction=0.02, pad=0.02)
        fig.colorbar(ax[2, -1].images[0], ax=ax[2:4, -1], fraction=0.02, pad=0.02)
        fig.colorbar(ax[4, -1].images[0], ax=[ax[4, -1]], fraction=0.02, pad=0.02)

        plt.suptitle(f"NZ ResShift 4x XYZ — {comp} — {tag}", fontsize=13)
        out = os.path.join(outdir, f"{tag}_{comp}.png")
        plt.savefig(out, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"已保存: {out}")


if __name__ == "__main__":
    main()
