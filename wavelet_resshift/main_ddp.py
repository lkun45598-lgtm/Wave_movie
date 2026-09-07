"""
main_ddp.py - 多卡 DDP 训练入口

@author Leizheng
@contributors kongzhiquan
@date 2026-02-07
@version 1.4.0

@changelog
  - 2026-02-11 Leizheng: v1.4.0 predict 模式禁用 load_ckpt 避免冗余加载
    - trainer 构建前将 load_ckpt 设为 False，predict 分支显式调 load_model
  - 2026-02-11 Leizheng: v1.3.0 新增 --mode predict 分支
    - predict 模式下加载最佳模型，调用 trainer.predict() 生成全图 SR 输出
  - 2026-02-07 Leizheng: v1.2.0 始终输出错误事件（不限 startup 阶段）
    - 训练阶段崩溃时 base.py 已输出详细 training_error，这里作为兜底
    - 区分 phase: startup / training，TypeScript 侧以最后收到的事件为准
  - 2026-02-07 Leizheng: v1.1.0 添加顶层 try-catch + rank 信息，finally 清理 dist
  - 原始版本: v1.0.0
"""

import os
import sys
import json
import traceback
from datetime import timedelta
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from config import parser
from utils.helper import (
    load_config,
    prepare_entrypoint_config,
    resolve_predict_checkpoint_path,
    save_config,
    set_seed,
    set_up_logger,
)
from trainers import _trainer_dict
from models import _model_dict
from datasets import _dataset_dict


def main():
    rank = -1
    trainer = None
    try:
        # ============ Step 1. 初始化分布式环境 ============
        # Dataset construction happens independently on every rank and can be
        # slow when thousands of small NPY files are read concurrently. Keep
        # the historical 10-minute default, but allow launchers to extend the
        # process-group timeout for that startup phase.
        timeout_minutes = max(
            1,
            int(os.environ.get("WAVELET_DDP_TIMEOUT_MINUTES", "10")),
        )
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            timeout=timedelta(minutes=timeout_minutes),
        )
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = dist.get_rank()
        torch.cuda.set_device(local_rank)

        # ============ Step 2. 解析参数与加载配置 ============
        args = parser.parse_args()
        args = vars(args)
        cli_mode = args.get('mode', 'train')
        args = load_config(args)
        args = prepare_entrypoint_config(args, cli_mode, single_process=False)
        args['train']['local_rank'] = local_rank
        args['train']['world_size'] = dist.get_world_size()
        args['train']['rank'] = rank

        # ============ Step 3. 只在 rank=0 初始化日志与保存配置 ============
        if rank == 0:
            saving_path, saving_name = set_up_logger(args)
            save_config(args, saving_path)
        else:
            saving_path, saving_name = None, None

        payload = [saving_path, saving_name]
        dist.broadcast_object_list(payload, src=0)
        saving_path, saving_name = payload

        args['train']['saving_path'] = saving_path
        args['train']['saving_name'] = saving_name

        # ============ Step 4. 固定随机种子与设备 ============
        set_seed(args['train'].get('seed', 42))
        torch.cuda.set_device(local_rank)

        # ============ Step 5. 构建 trainer（内部会构建 model、dataloader） ============
        # predict 模式不需要 __init__ 中的 load_ckpt（避免加载 optimizer/scheduler 状态），
        # 由 predict 分支显式调用 load_model 只加载模型权重
        mode = args.get('mode', 'train')
        if mode in {'predict', 'test'}:
            args['train']['load_ckpt'] = False

        trainer = _trainer_dict[args['model']['name']](args)

        # ============ Step 6. 根据 mode 执行对应流程 ============
        if mode == 'train':
            trainer.process()
        elif mode == 'predict':
            # 加载最佳模型
            ckpt_path = resolve_predict_checkpoint_path(args, saving_path)
            trainer.load_model(ckpt_path)
            trainer.predict()
        elif mode == 'test':
            ckpt_path = resolve_predict_checkpoint_path(args, saving_path)
            trainer.load_model(ckpt_path)
            test_metrics = trainer.evaluate(split='test')
            trainer.main_log("Test metrics: {}".format(test_metrics))
            trainer._log_json_event("final_test", metrics=test_metrics.to_dict())
    except Exception as e:
        # 始终输出结构化错误事件，确保 TypeScript 进程管理器能捕获
        # base.py 的 process() 可能已经输出过 training_error（带 epoch 等详细信息），
        # 这里作为兜底（尤其是 startup 阶段 trainer 还没创建的情况）
        error = {
            "event": "training_error",
            "error_type": type(e).__name__,
            "error_message": str(e),
            "traceback": traceback.format_exc(),
            "rank": rank,
            "local_rank": int(os.environ.get("LOCAL_RANK", -1)),
            "phase": "startup" if trainer is None else "training",
        }
        print(f"__event__{json.dumps(error, ensure_ascii=False)}__event__", flush=True)
        sys.exit(1)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
