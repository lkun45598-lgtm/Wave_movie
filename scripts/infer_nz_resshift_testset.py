#!/usr/bin/env python3
"""对 NZ ResShift 训练好的模型，推理测试集前 N 个样本并保存 test_samples.npz。

复用训练器基础设施（单卡），加载 best_model.pth 后调用 _save_test_samples。
用法:
    python infer_nz_resshift_testset.py --run <训练输出目录> --num 12 [--out <推理输出目录>]
"""
import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = PROJECT_ROOT / "wavelet_resshift"
sys.path.insert(0, str(TRAINING_DIR))

from utils.helper import load_config, set_seed, set_up_logger, save_config  # noqa: E402
from trainers import _trainer_dict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="训练输出目录(含 config.yaml / best_model.pth)")
    ap.add_argument("--num", type=int, default=12, help="推理测试样本数")
    ap.add_argument("--out", default=None, help="推理结果输出目录(默认 <run>/inference_N)")
    args_cli = ap.parse_args()

    run_dir = os.path.abspath(args_cli.run)
    cfg_path = os.path.join(run_dir, "config.yaml")
    ckpt_path = os.path.join(run_dir, "best_model.pth")
    for p in (cfg_path, ckpt_path):
        if not os.path.exists(p):
            sys.exit(f"缺少文件: {p}")

    out_dir = args_cli.out or os.path.join(run_dir, f"inference_{args_cli.num}")
    os.makedirs(out_dir, exist_ok=True)

    # 构建 args，走 predict 语义但保留 normalize（需要训练统计量）
    args = load_config({"config": cfg_path})
    args["mode"] = "predict"
    args.setdefault("data", {})["predict_only"] = True

    # 单卡，禁用分布式
    args["train"]["distribute"] = False
    args["train"]["load_ckpt"] = False
    args["train"]["saving_path"] = out_dir
    args["train"]["cuda"] = True
    args["train"]["device"] = 0
    args.setdefault("log", {})["log_dir"] = out_dir

    set_seed(args["train"].get("seed", 42))
    args["train"]["saving_path"] = out_dir

    model_name = args["model"]["name"]
    trainer = _trainer_dict[model_name](args)
    trainer.load_model(ckpt_path)
    trainer._save_test_samples(num_samples=args_cli.num)
    print(f"完成: {os.path.join(out_dir, 'test_samples.npz')}")


if __name__ == "__main__":
    main()
