#!/usr/bin/env python3
"""对 NZ ResShift 训练模型在完整测试集上评估 PSNR/RMSE/SSIM。

逐样本全图重建，不存图，输出整体统计 + 每通道统计，并写 CSV。
用法:
    python eval_nz_resshift_testset.py --run <训练输出目录> [--limit N]
"""
import argparse
import csv
import os
import sys

import numpy as np

TRAIN_DIR = "/data1/user/lz/wave_movie_new/Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked"
sys.path.insert(0, TRAIN_DIR)

from utils.helper import load_config, set_seed  # noqa: E402
from trainers import _trainer_dict  # noqa: E402


def psnr(sr, hr):
    mse = np.mean((sr - hr) ** 2)
    rng = hr.max() - hr.min()
    return 20 * np.log10(rng / np.sqrt(mse)) if mse > 0 and rng > 0 else float("inf")


def ssim(sr, hr):
    """单通道全局 SSIM（简化版，非滑窗）。"""
    mu_x, mu_y = sr.mean(), hr.mean()
    vx, vy = sr.var(), hr.var()
    cov = ((sr - mu_x) * (hr - mu_y)).mean()
    L = hr.max() - hr.min()
    if L <= 0:
        return 1.0
    c1, c2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    return ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / \
        ((mu_x ** 2 + mu_y ** 2 + c1) * (vx + vy + c2))


def summarize(name, arr):
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    return (f"{name:>6} | mean {a.mean():7.3f} | median {np.median(a):7.3f} | "
            f"std {a.std():6.3f} | p10 {np.percentile(a,10):7.3f} | "
            f"p90 {np.percentile(a,90):7.3f} | min {a.min():7.3f} | max {a.max():7.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--limit", type=int, default=0, help="仅评估前 N 个(0=全部)")
    args_cli = ap.parse_args()

    run_dir = os.path.abspath(args_cli.run)
    cfg_path = os.path.join(run_dir, "config.yaml")
    ckpt_path = os.path.join(run_dir, "best_model.pth")
    for p in (cfg_path, ckpt_path):
        if not os.path.exists(p):
            sys.exit(f"缺少文件: {p}")

    args = load_config({"config": cfg_path})
    args["mode"] = "predict"
    args.setdefault("data", {})["predict_only"] = True
    args["train"]["distribute"] = False
    args["train"]["load_ckpt"] = False
    args["train"]["saving_path"] = run_dir
    args["train"]["cuda"] = True
    args["train"]["device"] = 0
    args.setdefault("log", {})["log_dir"] = run_dir

    set_seed(args["train"].get("seed", 42))

    trainer = _trainer_dict[args["model"]["name"]](args)
    trainer.load_model(ckpt_path)
    trainer.model.eval()

    ds = trainer.test_loader.dataset
    dyn_vars = [str(v) for v in (ds.dyn_vars if ds.dyn_vars is not None else [])]
    n_total = len(ds.x)
    n = min(args_cli.limit, n_total) if args_cli.limit > 0 else n_total
    print(f"测试集样本数: {n_total}, 评估: {n}, 通道: {dyn_vars}")

    C = len(dyn_vars)
    per_ch = {"psnr": [[] for _ in range(C)],
              "rmse": [[] for _ in range(C)],
              "ssim": [[] for _ in range(C)]}
    rows = []

    import torch
    with torch.no_grad():
        for i in range(n):
            res = trainer._reconstruct_full_image(i)
            sr, hr = res["sr"], res["hr"]
            fname = ds.filenames[i] if ds.filenames is not None else f"sample_{i}"
            row = {"filename": fname}
            for c in range(C):
                sr_c, hr_c = sr[..., c], hr[..., c]
                p = psnr(sr_c, hr_c)
                r = float(np.sqrt(np.mean((sr_c - hr_c) ** 2)))
                s = float(ssim(sr_c, hr_c))
                per_ch["psnr"][c].append(p)
                per_ch["rmse"][c].append(r)
                per_ch["ssim"][c].append(s)
                row[f"{dyn_vars[c]}_psnr"] = p
                row[f"{dyn_vars[c]}_rmse"] = r
                row[f"{dyn_vars[c]}_ssim"] = s
            rows.append(row)
            if (i + 1) % 200 == 0:
                print(f"  已评估 {i+1}/{n}")

    # 写 CSV
    csv_path = os.path.join(run_dir, "testset_metrics.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 打印统计
    print("\n" + "=" * 88)
    print(f"完整测试集评估结果 (N={n})")
    print("=" * 88)
    all_psnr, all_rmse, all_ssim = [], [], []
    for c, v in enumerate(dyn_vars):
        print(f"\n[{v}]")
        print("  " + summarize("PSNR", per_ch["psnr"][c]))
        print("  " + summarize("RMSE", per_ch["rmse"][c]))
        print("  " + summarize("SSIM", per_ch["ssim"][c]))
        all_psnr += per_ch["psnr"][c]
        all_rmse += per_ch["rmse"][c]
        all_ssim += per_ch["ssim"][c]

    print("\n[全通道汇总]")
    print("  " + summarize("PSNR", all_psnr))
    print("  " + summarize("RMSE", all_rmse))
    print("  " + summarize("SSIM", all_ssim))
    print(f"\n逐样本指标已写入: {csv_path}")


if __name__ == "__main__":
    main()
