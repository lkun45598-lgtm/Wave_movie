#!/usr/bin/env python3
"""
在测试集上评估 4 个模型的 SR 指标（物理空间，全图重建）。
均匀抽样 N_EVAL 个样本，逐样本推理并累加 PSNR/corr/RMSE，不保存大数组。
"""
import sys
sys.path.insert(0, 'Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked')

import numpy as np
import torch
from tqdm import tqdm
from utils.helper import load_config
from trainers import _trainer_dict

N_EVAL = 500
CHANS = ['Vx', 'Vy', 'Vz']

MODELS = [
    ("Resshift", "outputs/nz_wavefield_resshift_xyz_4x_filtered"),
    ("EDSR",     "outputs/nz_wavefield_edsr_xyz_4x"),
    ("UNet2d",   "outputs/nz_wavefield_unet2d_xyz_4x"),
    ("SwinIR",   "outputs/nz_wavefield_swinir_xyz_4x"),
]


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    rng = b.max() - b.min()
    return 20 * np.log10(rng / np.sqrt(mse)) if mse > 0 and rng > 0 else float('inf')


def corr(a, b):
    a, b = a.ravel(), b.ravel()
    return 0.0 if a.std() < 1e-12 or b.std() < 1e-12 else float(np.corrcoef(a, b)[0, 1])


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def build_trainer(run_dir):
    args = load_config({"config": f"{run_dir}/config.yaml"})
    args["mode"] = "predict"
    args.setdefault("data", {})["predict_only"] = True
    args["train"]["distribute"] = False
    args["train"]["load_ckpt"] = False
    args["train"]["saving_path"] = run_dir
    args["train"]["cuda"] = True
    args["train"]["device"] = 0
    args.setdefault("log", {})["log_dir"] = run_dir
    trainer_cls = _trainer_dict[args["model"]["name"]]
    trainer = trainer_cls(args)
    trainer.load_model(f"{run_dir}/best_model.pth")
    trainer.model.eval()
    return trainer


def norm(s):
    return str(s).replace('.', '_')


def name_index_map(dataset):
    m = {}
    for i, fn in enumerate(dataset.filenames):
        m.setdefault(norm(fn), i)
    return m


def evaluate(run_dir, model_name, target_names):
    trainer = build_trainer(run_dir)
    # 按文件名解析成该模型自己的索引（保证四个模型评估同一批样本）
    n2i = name_index_map(trainer.test_loader.dataset)
    indices = [n2i[norm(t)] for t in target_names if norm(t) in n2i]
    missing = len(target_names) - len(indices)
    if missing:
        print(f"⚠️  {model_name}: {missing} 个样本未匹配到，跳过")
    # 每个通道累加 [psnr, corr, rmse] 列表
    acc = {ci: {'psnr': [], 'corr': [], 'rmse': []} for ci in range(len(CHANS))}
    with torch.no_grad():
        for idx in tqdm(indices, desc=model_name):
            res = trainer._reconstruct_full_image(idx)
            sr, hr = res['sr'], res['hr']  # [H, W, C]
            for ci in range(len(CHANS)):
                a, b = sr[:, :, ci], hr[:, :, ci]
                acc[ci]['psnr'].append(psnr(a, b))
                acc[ci]['corr'].append(corr(a, b))
                acc[ci]['rmse'].append(rmse(a, b))
    del trainer
    torch.cuda.empty_cache()
    return acc


if __name__ == "__main__":
    # 用第一个模型的 dataset 取全部文件名，均匀抽样 N_EVAL 个（按文件名，跨模型一致）
    probe = build_trainer(MODELS[0][1])
    all_names = [str(f) for f in probe.test_loader.dataset.filenames]
    del probe
    torch.cuda.empty_cache()

    n_total = len(all_names)
    n_eval = min(N_EVAL, n_total)
    pick = np.linspace(0, n_total - 1, n_eval).astype(int).tolist()
    pick = sorted(set(pick))
    target_names = [all_names[i] for i in pick]
    print(f"测试集总数={n_total}, 评估样本数={len(target_names)}")

    results = {}
    for model_name, run_dir in MODELS:
        try:
            results[model_name] = evaluate(run_dir, model_name, target_names)
        except Exception as e:
            print(f"❌ {model_name} 失败: {e}")
            import traceback; traceback.print_exc()

    # 打印结果表
    print("\n" + "=" * 66)
    print(f"测试集评估 ({len(target_names)} 样本, 物理空间)")
    print("=" * 66)
    for ci, cn in enumerate(CHANS):
        print(f"\n=== {cn} ===")
        print(f'{"model":10s} {"PSNR(dB)":>9s} {"corr":>7s} {"RMSE":>11s}')
        for m in results:
            a = results[m][ci]
            print(f'{m:10s} {np.mean(a["psnr"]):9.2f} {np.mean(a["corr"]):7.3f} '
                  f'{np.mean(a["rmse"]):11.3e}')

    print("\n=== all channels (mean over Vx,Vy,Vz) ===")
    print(f'{"model":10s} {"PSNR(dB)":>9s} {"corr":>7s} {"RMSE":>11s}')
    for m in results:
        ps = np.mean([np.mean(results[m][ci]['psnr']) for ci in range(len(CHANS))])
        cs = np.mean([np.mean(results[m][ci]['corr']) for ci in range(len(CHANS))])
        rs = np.mean([np.mean(results[m][ci]['rmse']) for ci in range(len(CHANS))])
        print(f'{m:10s} {ps:9.2f} {cs:7.3f} {rs:11.3e}')

    # 存结果，防止丢失
    import json
    summary = {'n_samples': len(target_names), 'channels': CHANS, 'models': {}}
    for m in results:
        summary['models'][m] = {
            cn: {
                'psnr': float(np.mean(results[m][ci]['psnr'])),
                'corr': float(np.mean(results[m][ci]['corr'])),
                'rmse': float(np.mean(results[m][ci]['rmse'])),
            } for ci, cn in enumerate(CHANS)
        }
    with open('outputs/testset_eval.json', 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\nsaved: outputs/testset_eval.json")
