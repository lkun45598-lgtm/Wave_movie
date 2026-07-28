#!/usr/bin/env python3
"""
对比所有训练完成的baseline模型
在物理空间上评估相同的测试样本
"""
import sys
sys.path.insert(0, 'Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked')

import numpy as np
import pandas as pd
from tqdm import tqdm
from utils.helper import load_config
from trainers import _trainer_dict

def evaluate_model(run_dir, model_name, num_samples=100):
    """评估一个模型在物理空间的指标"""
    cfg_path = f"{run_dir}/config.yaml"

    args = load_config({"config": cfg_path})
    args["mode"] = "predict"
    args.setdefault("data", {})["predict_only"] = True
    args["train"]["distribute"] = False
    args["train"]["load_ckpt"] = False
    args["train"]["saving_path"] = run_dir
    args["train"]["cuda"] = True
    args["train"]["device"] = 0
    args.setdefault("log", {})["log_dir"] = run_dir

    # 加载模型
    ckpt_path = f"{run_dir}/best_model.pth"
    trainer_cls = _trainer_dict[args["model"]["name"]]
    trainer = trainer_cls(args)
    trainer.load_model(ckpt_path)
    trainer.model.eval()

    dataset = trainer.test_loader.dataset
    n_total = len(dataset.x)
    n = min(num_samples, n_total)

    print(f"\n评估 {model_name}: {n}/{n_total} 样本")

    # 获取反归一化器
    norm_hr = getattr(dataset, 'hr_normalizer', None) or getattr(dataset, 'y_normalizer', None)
    norm_lr = getattr(dataset, 'lr_normalizer', None) or getattr(dataset, 'x_normalizer', None)

    # 逐样本评估
    results = {'Vx': [], 'Vy': [], 'Vz': []}

    for i in tqdm(range(n), desc=f"Eval {model_name}"):
        x = dataset.x[i].unsqueeze(0).to(trainer.device)  # [1, h, w, C]
        y = dataset.y[i]  # [H, W, C]

        # 模型推理
        import torch
        with torch.no_grad():
            if hasattr(trainer, 'use_amp') and trainer.use_amp:
                with torch.cuda.amp.autocast():
                    y_pred = trainer.inference(x, y, apply_known_constraint=False)
            else:
                y_pred = trainer.inference(x, y, apply_known_constraint=False)

        y_pred = y_pred.squeeze(0).cpu()  # [H, W, C]

        # 反归一化到物理空间
        if norm_hr is not None:
            y_phys = norm_hr.decode(y.unsqueeze(0)).squeeze(0)
            y_pred_phys = norm_hr.decode(y_pred.unsqueeze(0)).squeeze(0)
        else:
            y_phys = y
            y_pred_phys = y_pred

        y_phys = y_phys.cpu().numpy()
        y_pred_phys = y_pred_phys.cpu().numpy()

        # 逐通道计算指标
        for c, ch in enumerate(['Vx', 'Vy', 'Vz']):
            hr_c = y_phys[:, :, c]
            sr_c = y_pred_phys[:, :, c]

            mse = np.mean((sr_c - hr_c) ** 2)
            rng = hr_c.max() - hr_c.min()
            psnr = 20 * np.log10(rng / np.sqrt(mse)) if mse > 0 and rng > 0 else float("inf")

            # SSIM (简化版)
            mu_hr, mu_sr = hr_c.mean(), sr_c.mean()
            var_hr, var_sr = hr_c.var(), sr_c.var()
            cov = ((hr_c - mu_hr) * (sr_c - mu_sr)).mean()
            c1, c2 = 1e-4, 9e-4
            ssim = (2*mu_hr*mu_sr + c1) * (2*cov + c2) / ((mu_hr**2 + mu_sr**2 + c1) * (var_hr + var_sr + c2))

            results[ch].append({'psnr': psnr, 'ssim': ssim})

    # 统计结果
    summary = {}
    for ch in ['Vx', 'Vy', 'Vz']:
        psnr_vals = [r['psnr'] for r in results[ch]]
        ssim_vals = [r['ssim'] for r in results[ch]]
        summary[f'{ch}_psnr'] = np.mean(psnr_vals)
        summary[f'{ch}_ssim'] = np.mean(ssim_vals)

        print(f"  {ch}: PSNR={np.mean(psnr_vals):.2f} dB, SSIM={np.mean(ssim_vals):.3f}")

    # 全通道平均
    all_psnr = [r['psnr'] for ch in ['Vx', 'Vy', 'Vz'] for r in results[ch]]
    all_ssim = [r['ssim'] for ch in ['Vx', 'Vy', 'Vz'] for r in results[ch]]
    summary['avg_psnr'] = np.mean(all_psnr)
    summary['avg_ssim'] = np.mean(all_ssim)

    print(f"  平均: PSNR={np.mean(all_psnr):.2f} dB, SSIM={np.mean(all_ssim):.3f}")

    return summary

if __name__ == "__main__":
    print("="*80)
    print("Baseline模型对比评估（物理空间）")
    print("="*80)

    models = [
        ("Resshift", "outputs/nz_wavefield_resshift_xyz_4x_filtered"),
        ("EDSR", "outputs/nz_wavefield_edsr_xyz_4x"),
        ("UNet2d", "outputs/nz_wavefield_unet2d_xyz_4x"),
    ]

    results = []

    for model_name, run_dir in models:
        try:
            summary = evaluate_model(run_dir, model_name, num_samples=100)
            summary['model'] = model_name
            results.append(summary)
        except Exception as e:
            print(f"❌ {model_name} 评估失败: {e}")

    # 保存结果
    df = pd.DataFrame(results)
    if len(df) > 0:
        # 重新排列列顺序（如果列存在的话）
        cols = ['model']
        for c in ['avg_psnr', 'avg_ssim', 'Vx_psnr', 'Vx_ssim', 'Vy_psnr', 'Vy_ssim', 'Vz_psnr', 'Vz_ssim']:
            if c in df.columns:
                cols.append(c)
        df = df[cols]
        df.to_csv('outputs/baseline_comparison_physical.csv', index=False)

        print("\n" + "="*80)
        print("对比结果汇总")
        print("="*80)
        print(df.to_string(index=False))
        print(f"\n结果已保存到: outputs/baseline_comparison_physical.csv")
    else:
        print("\n❌ 没有成功评估的模型")
