#!/usr/bin/env python3
"""完整测试集评估 + 可视化(批量patch重建,关进度条,提速)。

产出:
  1) testset_metrics.csv          逐样本逐通道 PSNR/RMSE/SSIM(物理值空间)
  2) testset_metrics_dist.png     全测试集指标分布(直方图)
  3) testset_reps.png             代表性样本(best/median/worst)重建对比

用法:
  python eval_viz_nz_resshift_full.py --run <训练输出目录> [--limit N]
"""
import argparse
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

TRAIN_DIR = "/data1/user/lz/wave_movie_new/Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked"
sys.path.insert(0, TRAIN_DIR)
from utils.helper import load_config, set_seed  # noqa: E402
from trainers import _trainer_dict  # noqa: E402


def psnr(sr, hr):
    mse = np.mean((sr - hr) ** 2)
    rng = hr.max() - hr.min()
    return 20 * np.log10(rng / np.sqrt(mse)) if mse > 0 and rng > 0 else float("inf")


def ssim(sr, hr):
    mu_x, mu_y = sr.mean(), hr.mean()
    vx, vy = sr.var(), hr.var()
    cov = ((sr - mu_x) * (hr - mu_y)).mean()
    L = hr.max() - hr.min()
    if L <= 0:
        return 1.0
    c1, c2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    return float(((2 * mu_x * mu_y + c1) * (2 * cov + c2)) /
                 ((mu_x ** 2 + mu_y ** 2 + c1) * (vx + vy + c2)))


@torch.no_grad()
def reconstruct_multi(trainer, idxs):
    """一次重建多个样本:把这些样本的所有 patch 堆成一个大 batch 推理,
    再逐样本拼图 + PGN 反归一化(decode 需全图维度,故逐样本做)。

    Returns: list of (sr, hr) numpy arrays, 与 idxs 顺序对应。
    """
    ds = trainer.test_loader.dataset
    dev = trainer.device
    ps, scale = ds.patch_size, ds.scale
    lr_ps = ps // scale

    xs, ys, meta = [], [], []   # meta: (sample_slot, top, left)
    shapes = []
    for slot, idx in enumerate(idxs):
        x_full, y_full = ds.x[idx], ds.y[idx]
        H, W, C = y_full.shape
        shapes.append((H, W, C, y_full))
        positions = trainer._full_coverage_positions(H, W, ps)
        for (top, left) in positions:
            yp = y_full[top:top+ps, left:left+ps, :]
            xp = x_full[top//scale:top//scale+lr_ps, left//scale:left//scale+lr_ps, :]
            if hasattr(ds, "_append_condition_channels"):
                xp = ds._append_condition_channels(xp, idx, top//scale, left//scale)
            xs.append(xp); ys.append(yp); meta.append((slot, top, left))

    x_b = torch.stack(xs).to(dev)
    y_b = torch.stack(ys).to(dev)
    with torch.amp.autocast('cuda', enabled=trainer.use_amp):
        pred = trainer.inference(x_b, y_b,
                                 output_shape=trainer._temporal_output_shape(y_b),
                                 denoised_fn=None)
        pred = trainer._select_center_temporal_output(pred, trainer.temporal_output_window)
    pred = pred.cpu().float()

    nh = trainer.normalizer.get('hr') if isinstance(trainer.normalizer, dict) else trainer.normalizer
    # 余弦窗加权融合（与 base.py _reconstruct_full_image 一致，消除接缝）
    blend_win = trainer._patch_blend_window(ps)   # [ps, ps, 1]
    canvases = [(torch.zeros(H, W, C), torch.zeros(H, W, 1)) for (H, W, C, _) in shapes]
    for k, (slot, top, left) in enumerate(meta):
        cs, cc = canvases[slot]
        cs[top:top+ps, left:left+ps, :] += pred[k] * blend_win
        cc[top:top+ps, left:left+ps, :] += blend_win

    out = []
    for slot, (H, W, C, y_full) in enumerate(shapes):
        cs, cc = canvases[slot]
        sr_full = cs / cc.clamp(min=1e-6)
        if nh is not None:
            sr = nh.decode(sr_full.unsqueeze(0)).squeeze(0).numpy()
            hr = nh.decode(y_full.unsqueeze(0)).squeeze(0).numpy()
        else:
            sr, hr = sr_full.numpy(), y_full.numpy()
        out.append((sr, hr))
    return out


@torch.no_grad()
def reconstruct_full_nopatch(trainer, idxs):
    """整图一次性重建(不切 patch,无接缝伪影)。

    inference() 内部会把输入 pad 到 model_divisor 整数倍再裁回,
    所以直接喂全图即可。condition channel 用全图坐标 (top=0,left=0)。

    Returns: list of (sr, hr) numpy arrays(物理值),与 idxs 顺序对应。
    """
    ds = trainer.test_loader.dataset
    dev = trainer.device
    nh = trainer.normalizer.get('hr') if isinstance(trainer.normalizer, dict) else trainer.normalizer

    out = []
    for idx in idxs:
        x_full, y_full = ds.x[idx], ds.y[idx]     # [h,w,C] / [H,W,C] 归一化
        if hasattr(ds, "_append_condition_channels"):
            x_full = ds._append_condition_channels(x_full, idx, 0, 0)
        x_b = x_full.unsqueeze(0).to(dev)
        y_b = y_full.unsqueeze(0).to(dev)
        with torch.amp.autocast('cuda', enabled=trainer.use_amp):
            pred = trainer.inference(x_b, y_b,
                                     output_shape=trainer._temporal_output_shape(y_b),
                                     denoised_fn=None)
            pred = trainer._select_center_temporal_output(pred, trainer.temporal_output_window)
        sr_full = pred[0].cpu().float()
        if nh is not None:
            sr = nh.decode(sr_full.unsqueeze(0)).squeeze(0).numpy()
            hr = nh.decode(y_full.unsqueeze(0)).squeeze(0).numpy()
        else:
            sr, hr = sr_full.numpy(), y_full.numpy()
        out.append((sr, hr))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32,
                    help="每次并行重建的样本数(patch batch = batch * ~12)")
    a = ap.parse_args()
    run = os.path.abspath(a.run)
    cfg, ckpt = os.path.join(run, "config.yaml"), os.path.join(run, "best_model.pth")

    args = load_config({"config": cfg})
    args["mode"] = "predict"
    args.setdefault("data", {})["predict_only"] = True
    args["train"].update(distribute=False, load_ckpt=False, saving_path=run, cuda=True, device=0)
    args.setdefault("log", {})["log_dir"] = run
    set_seed(args["train"].get("seed", 42))

    trainer = _trainer_dict[args["model"]["name"]](args)
    trainer.load_model(ckpt)
    trainer.model.eval()
    # 关闭 resshift 采样进度条(inference 里硬编码 progress=True,这里包装强制关闭)
    if hasattr(trainer, "base_diffusion"):
        _orig = trainer.base_diffusion.p_sample_loop
        def _quiet(*aa, **kw):
            kw["progress"] = False
            return _orig(*aa, **kw)
        trainer.base_diffusion.p_sample_loop = _quiet

    ds = trainer.test_loader.dataset
    dyn = [str(v) for v in (ds.dyn_vars if ds.dyn_vars is not None else [])]
    C = len(dyn)
    N = len(ds.x)
    n = min(a.limit, N) if a.limit > 0 else N
    print(f"[eval] test={N} eval={n} chans={dyn}", flush=True)

    store = {"sr": {}, "hr": {}}   # 仅缓存代表性样本
    rows, P = [], {"psnr": [[] for _ in range(C)], "rmse": [[] for _ in range(C)],
                   "ssim": [[] for _ in range(C)]}
    import time
    t0 = time.time()
    for start in range(0, n, a.batch):
        idxs = list(range(start, min(start + a.batch, n)))
        results = reconstruct_multi(trainer, idxs)
        for i, (sr, hr) in zip(idxs, results):
            fn = ds.filenames[i] if ds.filenames is not None else f"s{i}"
            row = {"idx": i, "filename": fn}
            for c in range(C):
                sc, hc = sr[..., c], hr[..., c]
                p, r, s = psnr(sc, hc), float(np.sqrt(np.mean((sc-hc)**2))), ssim(sc, hc)
                P["psnr"][c].append(p); P["rmse"][c].append(r); P["ssim"][c].append(s)
                row[f"{dyn[c]}_psnr"], row[f"{dyn[c]}_rmse"], row[f"{dyn[c]}_ssim"] = p, r, s
            row["_mean_psnr"] = np.mean([row[f"{d}_psnr"] for d in dyn])
            rows.append(row)
            store["sr"][i], store["hr"][i] = sr, hr
        done = min(start + a.batch, n)
        dt = time.time() - t0
        print(f"  {done}/{n}  {dt:.0f}s  ({dt/done*1000:.0f}ms/sample)", flush=True)

    # CSV
    csv_path = os.path.join(run, "testset_metrics.csv")
    keys = [k for k in rows[0].keys() if k != "_mean_psnr"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in keys})

    _write_plots(run, dyn, P, rows, store)
    _print_summary(dyn, P, csv_path)


def _print_summary(dyn, P, csv_path):
    def stat(name, arr):
        a = np.asarray(arr); a = a[np.isfinite(a)]
        return (f"{name} mean={a.mean():.3f} median={np.median(a):.3f} "
                f"p10={np.percentile(a,10):.3f} p90={np.percentile(a,90):.3f} "
                f"min={a.min():.3f} max={a.max():.3f}")
    print("\n" + "="*80)
    allp = []
    for c, v in enumerate(dyn):
        print(f"[{v}]  " + stat("PSNR", P["psnr"][c]))
        print(f"     " + stat("RMSE", P["rmse"][c]))
        print(f"     " + stat("SSIM", P["ssim"][c]))
        allp += P["psnr"][c]
    print("[全通道] " + stat("PSNR", allp))
    print(f"CSV: {csv_path}")


def _write_plots(run, dyn, P, rows, store):
    C = len(dyn)
    # --- 图1: 指标分布直方图 (PSNR/RMSE/SSIM x 通道) ---
    fig, axes = plt.subplots(3, C, figsize=(C * 4, 9))
    if C == 1:
        axes = axes[:, None]
    metrics = [("PSNR (dB)", "psnr"), ("RMSE", "rmse"), ("SSIM", "ssim")]
    for mi, (mlabel, mkey) in enumerate(metrics):
        for c in range(C):
            ax = axes[mi, c]
            data = np.asarray(P[mkey][c]); data = data[np.isfinite(data)]
            ax.hist(data, bins=50, color="steelblue", alpha=0.8)
            ax.axvline(np.median(data), color="red", ls="--", lw=1.2,
                       label=f"median={np.median(data):.2f}")
            ax.axvline(data.mean(), color="orange", ls=":", lw=1.2,
                       label=f"mean={data.mean():.2f}")
            if mi == 0:
                ax.set_title(dyn[c], fontsize=12, fontweight="bold")
            if c == 0:
                ax.set_ylabel(mlabel, fontsize=11)
            ax.legend(fontsize=8)
    plt.suptitle(f"NZ ResShift 4x - Full test set metric distribution (N={len(rows)})", fontsize=13)
    plt.tight_layout()
    p1 = os.path.join(run, "testset_metrics_dist.png")
    plt.savefig(p1, dpi=110, bbox_inches="tight"); plt.close()
    print(f"已保存: {p1}")

    # --- 图2: 代表性样本 best/median/worst 重建对比 ---
    order = sorted(rows, key=lambda r: r["_mean_psnr"])
    picks = [("worst", order[0]), ("median", order[len(order) // 2]),
             ("best", order[-1])]
    fig, axes = plt.subplots(len(picks) * C, 3, figsize=(9, 3 * len(picks) * C))
    r_i = 0
    for tag, rr in picks:
        idx = rr["idx"]
        sr, hr = store["sr"][idx], store["hr"][idx]
        for c in range(C):
            hc, sc = hr[..., c], sr[..., c]
            vmax = np.percentile(np.abs(hc), 99) or 1e-6
            kw = dict(cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            axes[r_i, 0].imshow(sc, **kw)
            axes[r_i, 1].imshow(hc, **kw)
            im = axes[r_i, 2].imshow(sc - hc, cmap="RdBu_r",
                                     vmin=-vmax * 0.3, vmax=vmax * 0.3)
            axes[r_i, 0].set_ylabel(f"{tag}\n{dyn[c]}", fontsize=9)
            if r_i == 0:
                axes[r_i, 0].set_title("SR"); axes[r_i, 1].set_title("HR")
                axes[r_i, 2].set_title("Error")
            axes[r_i, 0].text(0.5, -0.09, f"PSNR={rr[f'{dyn[c]}_psnr']:.2f}dB",
                              transform=axes[r_i, 0].transAxes, ha="center",
                              fontsize=8, color="darkred")
            for ax in axes[r_i]:
                ax.set_xticks([]); ax.set_yticks([])
            r_i += 1
    plt.suptitle("Representative samples (worst / median / best, by mean PSNR)", fontsize=12)
    plt.tight_layout()
    p2 = os.path.join(run, "testset_reps.png")
    plt.savefig(p2, dpi=115, bbox_inches="tight"); plt.close()
    print(f"已保存: {p2}")


if __name__ == "__main__":
    main()
