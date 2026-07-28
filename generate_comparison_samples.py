#!/usr/bin/env python3
"""
对4个模型用相同的测试样本进行推理，保存结果用于可视化对比
"""
import sys
sys.path.insert(0, 'Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked')

import numpy as np
import torch
from tqdm import tqdm
from utils.helper import load_config
from trainers import _trainer_dict

def resolve_indices(dataset, target_names):
    """把目标文件名列表映射到 dataset 索引（按 dataset.filenames 匹配）。

    dataset.filenames 里可能是 'S1.ABAZ_000004' 或 'S1_ABAZ_000004'，
    统一把 '.'/'_' 归一化后再匹配。
    """
    def norm(s):
        return str(s).replace('.', '_')

    name_to_idx = {}
    for i, fn in enumerate(dataset.filenames):
        name_to_idx.setdefault(norm(fn), i)

    idxs = []
    for t in target_names:
        key = norm(t)
        if key in name_to_idx:
            idxs.append(name_to_idx[key])
        else:
            print(f"⚠️  未找到样本 {t}，跳过")
    return idxs


def generate_samples(run_dir, model_name, target_names):
    """对指定样本（按文件名）进行推理，返回SR结果（物理空间）"""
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

    ckpt_path = f"{run_dir}/best_model.pth"
    trainer_cls = _trainer_dict[args["model"]["name"]]
    trainer = trainer_cls(args)
    trainer.load_model(ckpt_path)
    trainer.model.eval()

    dataset = trainer.test_loader.dataset
    sample_indices = resolve_indices(dataset, target_names)
    print(f"\n推理 {model_name}: {len(sample_indices)} 样本 (idx={sample_indices})")

    sr_list = []
    hr_list = []
    lr_list = []
    filenames = []

    with torch.no_grad():
        for idx in tqdm(sample_indices, desc=model_name):
            # 使用全图重建（物理空间）
            res = trainer._reconstruct_full_image(idx)
            sr_list.append(res['sr'])  # [H, W, C]
            hr_list.append(res['hr'])  # [H, W, C]
            lr_list.append(res['lr'])  # [h, w, C]

            fname = dataset.filenames[idx] if dataset.filenames is not None else f"sample_{idx}"
            filenames.append(fname)

    return {
        'sr': np.stack(sr_list),
        'hr': np.stack(hr_list),
        'lr': np.stack(lr_list),
        'filenames': filenames,
    }

if __name__ == "__main__":
    # 选择震源靠近域中心、波前已发育且完整包在域内的样本
    # （边缘能量低 + active 面积适中，避免波前跑出画面）
    target_names = [
        "S1.MAVZ_000021",
        "S1.NGZ_000022",
        "S1.OAHZ_000021",
        "S1.VRZ_000022",
        "S1.NZ01_000021",
        "S1.NZ06_000022",
        "S1.WATZ_000023",
        "S1.NZ03_000022",
    ]

    print("="*80)
    print(f"生成对比样本: {len(target_names)} 个样本 (发育+完整波前)")
    print(f"样本: {target_names}")
    print("="*80)

    models = [
        ("Resshift", "outputs/nz_wavefield_resshift_xyz_4x_filtered"),
        ("EDSR", "outputs/nz_wavefield_edsr_xyz_4x"),
        ("UNet2d", "outputs/nz_wavefield_unet2d_xyz_4x"),
        ("SwinIR", "outputs/nz_wavefield_swinir_xyz_4x"),
    ]

    all_results = {}

    for model_name, run_dir in models:
        try:
            result = generate_samples(run_dir, model_name, target_names)
            all_results[model_name] = result
        except Exception as e:
            print(f"❌ {model_name} 推理失败: {e}")
            import traceback
            traceback.print_exc()

    # 保存所有结果到一个文件
    save_dict = {}

    # 保存HR和LR（所有模型共享，用第一个成功的模型的）
    first_model = list(all_results.keys())[0]
    save_dict['hr'] = all_results[first_model]['hr']
    save_dict['lr'] = all_results[first_model]['lr']
    save_dict['filenames'] = np.array(all_results[first_model]['filenames'])

    # 保存每个模型的SR
    for model_name, result in all_results.items():
        save_dict[f'sr_{model_name}'] = result['sr']

    np.savez_compressed('outputs/comparison_samples.npz', **save_dict)

    print("\n" + "="*80)
    print(f"✅ 已保存 {len(all_results)} 个模型的推理结果")
    print(f"   样本数: {len(target_names)}")
    print(f"   模型: {list(all_results.keys())}")
    print(f"   文件: outputs/comparison_samples.npz")
    print("="*80)
