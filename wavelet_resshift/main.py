"""
main.py - 单卡训练入口

@author Leizheng
@contributors kongzhiquan
@date 2026-02-07
@version 1.5.0

@changelog
  - 2026-02-11 Leizheng: v1.5.0 错误事件 phase 字段使用实际 mode 值
  - 2026-02-11 Leizheng: v1.4.0 predict 模式禁用 load_ckpt 避免冗余加载
    - trainer 构建前将 load_ckpt 设为 False，predict 分支显式调 load_model
  - 2026-02-11 Leizheng: v1.3.0 新增 --mode predict 分支
    - predict 模式下加载最佳模型，调用 trainer.predict() 生成全图 SR 输出
  - 2026-02-07 Leizheng: v1.2.0 始终输出错误事件（不限 startup 阶段）
  - 2026-02-07 Leizheng: v1.1.0 添加顶层 try-catch，结构化错误输出
  - 原始版本: v1.0.0
"""

import os
import sys
import json
import traceback

from config import parser
from utils.helper import (
    load_config,
    prepare_entrypoint_config,
    resolve_predict_checkpoint_path as _resolve_predict_checkpoint_path,
    save_config,
    set_seed,
    set_up_logger,
)
from trainers import _trainer_dict
from models import _model_dict
from datasets import _dataset_dict


def resolve_predict_checkpoint_path(args, saving_path):
    """Resolve model weights for predict mode.

    ``train.ckpt_path`` is for resuming training, so predict mode should not use it
    by default. Use ``train.predict_ckpt_path`` only when an explicit prediction
    checkpoint override is needed.
    """
    return _resolve_predict_checkpoint_path(args, saving_path)


def main():
    trainer = None
    try:
        args = parser.parse_args()
        args = vars(args)
        cli_mode = args.get('mode', 'train')
        args = load_config(args)
        args = prepare_entrypoint_config(args, cli_mode, single_process=True)

        saving_path, saving_name = set_up_logger(args)

        set_seed(args['train'].get('seed', 42))
        args['train']['saving_path'] = saving_path
        args['train']['saving_name'] = saving_name
        save_config(args, saving_path)

        model_name = args['model']['name']

        # predict 模式不需要 __init__ 中的 load_ckpt（避免加载 optimizer/scheduler 状态），
        # 由 predict 分支显式调用 load_model 只加载模型权重
        mode = args.get('mode', 'train')
        if mode in {'predict', 'test'}:
            args['train']['load_ckpt'] = False

        trainer = _trainer_dict[model_name](args)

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
        # 始终输出结构化错误事件
        # base.py 的 process() 可能已经输出过 training_error（带 epoch 等详细信息），
        # 这里作为兜底（尤其是 startup 阶段 trainer 还没创建的情况）
        error = {
            "event": "training_error",
            "error_type": type(e).__name__,
            "error_message": str(e),
            "traceback": traceback.format_exc(),
            "phase": "startup" if trainer is None else mode,
        }
        print(f"__event__{json.dumps(error, ensure_ascii=False)}__event__", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
