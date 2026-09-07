"""
Base trainer for ocean SR training (masked version).

@author Leizheng
@contributors kongzhiquan
@date 2026-02-06
@version 5.2.0

@changelog
  - 2026-02-25 Leizheng: v5.2.0 修复 __event__ 双重输出 Bug
    - _log_json_event 恢复 print 到 stdout（tqdm 默认走 stderr，无冲突）
    - 移除 self.main_log(json_str)：经 StreamHandler 写 stderr，
      TypeScript 同时解析 stdout/stderr 两个 buffer 导致事件被处理两次
    - except 块补充 epoch_bar.close() 防止异常路径资源泄漏
  - 2026-02-11 Leizheng: v5.1.1 predict() 重复推理注释说明
    - _save_test_samples() 调用处添加注释，说明与 predict 循环的重复推理问题
  - 2026-02-11 Leizheng: v5.1.0 predict() 结构化事件输出 + 错误捕获
    - predict_start / predict_progress / predict_end 事件供 TypeScript 进程管理器感知
    - try-catch 包裹并输出 training_error + phase="predict"
    - predict() 完成后调用 _save_test_samples() 生成可视化数据
  - 2026-02-11 Leizheng: v5.0.0 Patch 模式全图重建 + 独立推理流程
    - 新增 _full_coverage_positions() 全覆盖 patch 网格函数（含边界补丁）
    - 新增 _reconstruct_full_image() 方法：patch 拼接 + 重叠平均 + 反归一化
    - 改造 _save_test_samples(): patch 模式下调用全图重建，输出物理值全图
    - 新增 predict() 方法：对测试集全样本执行全图 SR 推理并保存 NPY
  - 2026-02-09 kongzhiquan: v4.5.1 test_samples.npz 追加经纬度/变量名/文件名元数据
  - 2026-02-09 kongzhiquan: v4.5.0 测试样本保存用于可视化
    - 新增 _save_test_samples() 方法，保存前 N 条测试样本的 LR/SR/HR 到 npz
    - process() 在加载最佳模型后自动调用，输出 test_samples.npz
  - 2026-02-08 Leizheng: v4.4.0 PGN+Patch 兼容 + dir() 修复
    - evaluate() 中 patch 模式下跳过 PGN decode（避免空间维度不匹配）
    - __init__ 新增 self.patch_mode 标志
    - 修复 'epoch' in dir() → 'epoch' in locals()
  - 2026-02-08 Leizheng: v4.3.0 验证 OOM 防护
    - evaluate() 前调用 torch.cuda.empty_cache() 释放碎片化缓存
    - evaluate() 改为逐 batch 计算 metrics，不再累积 all_y/all_y_pred
    - valid_loader/test_loader 在 DDP 模式下加 DistributedSampler
  - 2026-02-07 Leizheng: v4.2.0 修复事件输出通道
    - _log_json_event 直接 print 到 stdout（不再依赖 logging.info → stderr）
    - training_error 事件在所有 rank 输出（不限主进程），确保多卡崩溃可被捕获
  - 2026-02-07 Leizheng: v4.1.0 process() 添加 try-catch 结构化错误输出
    - 训练崩溃时输出 training_error 事件，包含错误类型/消息/traceback/epoch
    - 新增 _current_epoch 跟踪当前训练轮次
  - 2026-02-07 Leizheng: v4.0.0 通用模型尺寸适配
    - 新增 _pad_to_divisible() / _crop_to_original() 工具方法
    - 从 data_args 读取 model_divisor，inference() 自动 pad/crop
    - 覆盖 UNet2d 等标准模型，扩散模型由各自 diffusion.py 处理
  - 2026-02-07 Leizheng: v3.0.0 AMP 混合精度 + Gradient Checkpointing
    - 新增 use_amp / gradient_checkpointing 配置项
    - train() 使用 torch.amp.autocast + GradScaler
    - evaluate() 使用 autocast 加速推理
    - gradient checkpointing 包装 model forward 降低激活显存
    - save_ckpt / load_ckpt 保存/恢复 scaler 状态
  - 2026-02-07 kongzhiquan: v2.1.0 添加结构化日志输出
    - 训练开始/结束时输出 training_start/training_end 事件
    - 每个 epoch 输出 epoch_train/epoch_valid 事件
    - 最终评估输出 final_valid/final_test 事件
    - 所有事件使用 JSON 格式，便于报告生成脚本解析
  - 2026-02-06 Leizheng: v2.0.0 集成陆地掩码支持
    - build_data() 加载 mask_hr / mask_lr
    - build_loss() 改用 MaskedLpLoss
    - build_evaluator() 改用 MaskedEvaluator
    - train() / evaluate() 传入 mask
  - 原始版本: v1.0.0
"""

import os
import json
import torch
import wandb
import logging
import numpy as np
import torch.nn.functional as F
from datetime import datetime

import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
import sys
from utils.loss import LossRecord, LpLoss, MaskedLpLoss, MaskedCompositeSRLoss
from utils.ddp import debug_barrier
from utils.metrics import Evaluator, MaskedEvaluator
from functools import partial
import torch.utils.checkpoint
from models import _model_dict
from datasets import _dataset_dict


def _normalizer_decode(normalizer, x):
    if normalizer is None:
        return x
    if hasattr(normalizer, "decode"):
        return normalizer.decode(x)
    return x


def _normalizer_encode(normalizer, x):
    if normalizer is None:
        return x

    shape = x.shape
    batch_size = x.shape[0]
    channels = x.shape[-1]
    flat = x.reshape(batch_size, -1, channels)

    if hasattr(normalizer, "mean") and hasattr(normalizer, "std"):
        mean = normalizer.mean.to(device=x.device, dtype=x.dtype)
        std = normalizer.std.to(device=x.device, dtype=x.dtype)
        eps = getattr(normalizer, "eps", 1e-5)
        return ((flat - mean) / (std + eps)).reshape(shape)

    return normalizer.encode(flat).reshape(shape)


def build_hr_bicubic_baseline(x, target_shape, normalizer=None, source_channels=None):
    """Build bicubic-upsampled LR encoded in the HR target space."""
    norm_lr = normalizer.get("lr") if isinstance(normalizer, dict) else normalizer
    norm_hr = normalizer.get("hr") if isinstance(normalizer, dict) else normalizer

    x_phys = _normalizer_decode(norm_lr, x)
    if source_channels is not None:
        x_phys = x_phys[..., source_channels]
    if x_phys.shape[-1] != target_shape[-1]:
        raise ValueError(
            "LR baseline channel count must match HR target channels: "
            f"{x_phys.shape[-1]} != {target_shape[-1]}. "
            "For temporal inputs, set residual source channels to the center-frame channels."
        )
    baseline_phys = F.interpolate(
        x_phys.permute(0, 3, 1, 2),
        size=(target_shape[1], target_shape[2]),
        mode="bicubic",
        align_corners=False,
    ).permute(0, 2, 3, 1)
    return _normalizer_encode(norm_hr, baseline_phys).reshape(target_shape)


def apply_sparse_known_constraint(
    pred,
    x,
    observed_value_channels,
    mask_channel,
):
    """Force known sparse observation points to keep their input values."""
    if observed_value_channels is None:
        raise ValueError("observed_value_channels must be set for sparse known constraint")
    if mask_channel is None:
        raise ValueError("mask_channel must be set for sparse known constraint")

    observed = x[..., observed_value_channels]
    if observed.ndim == pred.ndim - 1:
        observed = observed.unsqueeze(-1)
    if observed.shape[-1] != pred.shape[-1]:
        raise ValueError(
            "Observed sparse value channel count must match prediction channels: "
            f"{observed.shape[-1]} != {pred.shape[-1]}"
        )

    if isinstance(mask_channel, (list, tuple)):
        mask = x[..., [int(channel) for channel in mask_channel]]
    else:
        mask = x[..., int(mask_channel)]
    if mask.ndim == pred.ndim - 1:
        mask = mask.unsqueeze(-1)
    if mask.shape[-1] == 1 and pred.shape[-1] != 1:
        mask = mask.expand(*mask.shape[:-1], pred.shape[-1])
    if mask.shape[-1] != pred.shape[-1]:
        raise ValueError(
            "Observed sparse mask channel count must match prediction channels: "
            f"{mask.shape[-1]} != {pred.shape[-1]}"
        )

    if observed.shape[1:3] != pred.shape[1:3]:
        observed = F.interpolate(
            observed.permute(0, 3, 1, 2),
            size=pred.shape[1:3],
            mode="bicubic",
            align_corners=False,
        ).permute(0, 2, 3, 1)
        mask = F.interpolate(
            mask.permute(0, 3, 1, 2),
            size=pred.shape[1:3],
            mode="nearest",
        ).permute(0, 2, 3, 1)

    output_dtype = torch.promote_types(pred.dtype, observed.dtype)
    pred = pred.to(dtype=output_dtype)
    mask = (mask > 0.5).to(dtype=output_dtype, device=pred.device)
    observed = observed.to(dtype=output_dtype, device=pred.device)
    return pred * (1.0 - mask) + observed * mask


def _expand_mask_to_target(mask, target):
    """Return a bool mask shaped [B, H, W, 1] for a channel-last target."""
    if mask is None:
        return torch.ones(
            target.shape[:-1] + (1,),
            dtype=torch.bool,
            device=target.device,
        )

    mask = mask.to(device=target.device)
    if mask.dtype != torch.bool:
        mask = mask > 0

    if mask.ndim == 2:
        mask = mask.unsqueeze(0).unsqueeze(-1)
    elif mask.ndim == 3:
        if mask.shape[-1] == 1:
            mask = mask.unsqueeze(0)
        else:
            mask = mask.unsqueeze(-1)

    if mask.ndim != 4:
        raise ValueError(f"Mask must be 2D, 3D, or 4D, got shape {tuple(mask.shape)}")

    if mask.shape[1:3] != target.shape[1:3]:
        mask = F.interpolate(
            mask.to(dtype=target.dtype).permute(0, 3, 1, 2),
            size=target.shape[1:3],
            mode="nearest",
        ).permute(0, 2, 3, 1) > 0.5

    if mask.shape[0] == 1 and target.shape[0] != 1:
        mask = mask.expand(target.shape[0], -1, -1, -1)
    elif mask.shape[0] != target.shape[0]:
        raise ValueError(
            f"Mask batch size must be 1 or match target batch: "
            f"{mask.shape[0]} != {target.shape[0]}"
        )

    if mask.shape[-1] != 1:
        mask = mask.any(dim=-1, keepdim=True)

    return mask


def build_sparse_loss_mask(
    base_mask,
    x,
    y,
    *,
    mode="static",
    observed_mask_channel=None,
    active_threshold=0.0,
):
    """Build the training/evaluation mask for sparse wavefield reconstruction.

    Modes:
      - static: existing behavior, use the dataset/static valid-region mask.
      - missing: train only unobserved sparse locations.
      - active: train only target pixels whose magnitude exceeds active_threshold.
      - active_missing: intersection of missing and active.
    """
    mode = str(mode or "static").lower()
    loss_mask = _expand_mask_to_target(base_mask, y)

    if mode in {"static", "valid", "base"}:
        return loss_mask

    if mode in {"missing", "unobserved", "active_missing"}:
        if observed_mask_channel is None:
            raise ValueError(
                f"loss_mask_mode={mode!r} requires observed_mask_channel"
            )
        observed = _expand_mask_to_target(x[..., int(observed_mask_channel)], y)
        loss_mask = loss_mask & (~observed)

    if mode in {"active", "active_missing"}:
        if y.shape[-1] > 1:
            amplitude = torch.linalg.vector_norm(y, ord=2, dim=-1, keepdim=True)
        else:
            amplitude = torch.abs(y)
        loss_mask = loss_mask & (amplitude > float(active_threshold))

    if mode not in {"missing", "unobserved", "active", "active_missing"}:
        raise ValueError(
            "loss_mask_mode must be one of static, missing, active, active_missing; "
            f"got {mode!r}"
        )

    return loss_mask


class BaseTrainer:
    def __init__(self, args):
        self.args = args
        self.model_args = args['model']
        self.data_args = args['data']
        self.optim_args = args['optimize']
        self.scheduler_args = args['schedule']
        self.train_args = args['train']
        self.log_args = args['log']

        self.set_distribute()

        # AMP 混合精度 + Gradient Checkpointing
        self.use_amp = self.train_args.get('use_amp', False) and torch.cuda.is_available()
        self.gradient_checkpointing = self.train_args.get('gradient_checkpointing', False)
        self.scaler = torch.amp.GradScaler(enabled=self.use_amp)

        # 模型整除要求（用于 inference pad/crop）
        self.model_divisor = self.data_args.get('model_divisor', 1)

        # Patch 模式标志（影响验证时是否做 decode）
        self.patch_mode = self.data_args.get('patch_size', None) is not None
        self.residual_learning = bool(
            self.model_args.get('residual_learning', self.train_args.get('residual_learning', False))
        )
        self.sparse_known_constraint = bool(
            self.model_args.get(
                'sparse_known_constraint',
                self.train_args.get('sparse_known_constraint', False),
            )
        )
        self.sparse_known_constraint_train = bool(
            self.model_args.get(
                'sparse_known_constraint_train',
                self.train_args.get('sparse_known_constraint_train', True),
            )
        )
        self.sparse_known_value_channels = self.model_args.get(
            'sparse_known_value_channels',
            self.data_args.get('sparse_known_value_channels', None),
        )
        self.sparse_known_mask_channel = self.model_args.get(
            'sparse_known_mask_channel',
            self.data_args.get('sparse_known_mask_channel', None),
        )
        if self.sparse_known_constraint:
            if self.sparse_known_value_channels is None:
                raise ValueError(
                    "sparse_known_constraint requires sparse_known_value_channels"
                )
            if self.sparse_known_mask_channel is None:
                raise ValueError(
                    "sparse_known_constraint requires sparse_known_mask_channel"
                )
        self.loss_mask_mode = str(
            self.optim_args.get(
                'loss_mask_mode',
                self.train_args.get('loss_mask_mode', 'static'),
            )
        ).lower()
        self.loss_mask_observed_channel = self.optim_args.get(
            'loss_mask_observed_channel',
            self.sparse_known_mask_channel,
        )
        self.loss_active_threshold = float(
            self.optim_args.get(
                'loss_active_threshold',
                self.train_args.get('loss_active_threshold', 0.0),
            )
        )
        self.temporal_consistency_weight = float(
            self.optim_args.get('temporal_consistency_weight', 0.0)
        )
        self.temporal_consistency_observed_channel = self.optim_args.get(
            'temporal_consistency_observed_channel',
            self.loss_mask_observed_channel,
        )
        self.temporal_output_window = int(
            self.model_args.get(
                'temporal_output_window',
                self.optim_args.get('temporal_output_window', 1),
            )
            or 1
        )
        if self.temporal_output_window < 1 or self.temporal_output_window % 2 == 0:
            raise ValueError(
                f"temporal_output_window must be a positive odd integer, got {self.temporal_output_window}"
            )
        self.grad_clip = self.optim_args.get('grad_clip', self.train_args.get('grad_clip', None))
        self.nan_guard = bool(self.train_args.get('nan_guard', True))
        self.residual_source_channels = self._resolve_residual_source_channels()

        self.logger = logging.info if self.log_args.get('log', True) else print
        self.wandb = self.log_args.get('wandb', False)
        if self.check_main_process() and self.wandb:
            wandb.init(
                project=self.log_args.get('wandb_project', 'default'),
                name=self.train_args.get('saving_name', 'experiment'),
                tags=[self.model_args.get('name', 'model'), self.data_args.get('name', 'dataset')],
                config=args)

        self.model_name = self.model_args['name']
        self.main_log("Building {} model".format(self.model_name))
        self.model = self.build_model()
        self.apply_init()

        self.start_epoch = 0
        self.optimizer = self.build_optimizer()
        self.scheduler = self.build_scheduler()


        if self.train_args.get('load_ckpt', False):
            self.load_ckpt(self.train_args['ckpt_path'])



        self.model = self.model.to(self.device)

        if self.dist:
            if self.dist_mode == 'DP':
                self.device_ids = self.train_args.get('device_ids', range(torch.cuda.device_count()))
                self.model = torch.nn.DataParallel(self.model, device_ids=self.device_ids)
                self.main_log("Using DataParallel with GPU: {}".format(self.device_ids))
            elif self.dist_mode == 'DDP':
                self.local_rank = self.train_args.get('local_rank', 0)
                torch.cuda.set_device(self.local_rank)
                self.model = self.model.to(self.local_rank)
                self.model = DDP(
                    self.model,
                    device_ids=[self.local_rank],
                    output_device=self.local_rank)

        for p in self.model.parameters():
            if not p.is_contiguous():
                p.data = p.data.contiguous()

        self.loss_fn = self.build_loss()
        self.evaluator = self.build_evaluator()

        self.main_log("Model: {}".format(self.model))
        self.main_log("Model parameters: {:.2f}M".format(sum(p.numel() for p in self.model.parameters()) / 1e6))
        self.main_log("Optimizer: {}".format(self.optimizer))
        self.main_log("Scheduler: {}".format(self.scheduler))
        if self.use_amp:
            self.main_log("AMP mixed precision: ENABLED")
        if self.gradient_checkpointing:
            self.main_log("Gradient checkpointing: ENABLED")
        if self.residual_learning:
            self.main_log("Residual learning: ENABLED (SR = bicubic(LR) + model residual)")
            if self.residual_source_channels is not None:
                self.main_log("Residual baseline source channels: {}".format(self.residual_source_channels))
        if self.sparse_known_constraint:
            self.main_log(
                "Sparse known constraint: ENABLED "
                "(observed_value_channels={}, mask_channel={}, train_apply={})".format(
                    self.sparse_known_value_channels,
                    self.sparse_known_mask_channel,
                    self.sparse_known_constraint_train,
                )
            )
        if self.loss_mask_mode not in {"static", "valid", "base"}:
            self.main_log(
                "Loss mask mode: {} "
                "(observed_mask_channel={}, active_threshold={})".format(
                    self.loss_mask_mode,
                    self.loss_mask_observed_channel,
                    self.loss_active_threshold,
                )
            )
        if self.grad_clip is not None:
            self.main_log("Gradient clipping: max_norm={}".format(self.grad_clip))
        if self.temporal_consistency_weight:
            self.main_log(
                "Temporal consistency loss: weight={} observed_mask_channel={}".format(
                    self.temporal_consistency_weight,
                    self.temporal_consistency_observed_channel,
                )
            )

        self.data = self.data_args['name']
        self.main_log("Loading {} dataset".format(self.data))
        self.build_data()
        if (
            self.residual_learning
            and self.patch_mode
            and self.data_args.get('normalizer_type', 'PGN') == 'PGN'
        ):
            raise ValueError(
                "residual_learning with PGN currently requires full-image training "
                "(patch_size must be null), because HR PGN statistics are full-grid shaped."
            )
        self.main_log("Train dataset size: {}".format(len(self.train_loader.dataset)))
        self.main_log("Valid dataset size: {}".format(len(self.valid_loader.dataset)))
        self.main_log("Test dataset size: {}".format(len(self.test_loader.dataset)))

        self.epochs = self.train_args['epochs']
        self.eval_freq = self.train_args['eval_freq']
        self.patience = self.train_args['patience']

        self.saving_best = self.train_args.get('saving_best', True)
        self.saving_ckpt = self.train_args.get('saving_ckpt', False)
        self.ckpt_freq = self.train_args.get('ckpt_freq', 100)
        self.ckpt_max = self.train_args.get('ckpt_max', 5)
        self.saving_path = self.train_args.get('saving_path', None)

    def _unwrap(self):
        if isinstance(self.model, (DDP, nn.DataParallel)):
            return self.model.module
        return self.model

    def _resolve_residual_source_channels(self):
        explicit_channels = self.data_args.get('residual_source_channels', None)
        if explicit_channels is not None:
            return list(explicit_channels)

        temporal_window = int(self.data_args.get('temporal_window', 1) or 1)
        dyn_vars = self.data_args.get('lr_dyn_vars', self.data_args.get('dyn_vars', []))
        if temporal_window <= 1 or not dyn_vars:
            return None

        center = temporal_window // 2
        channels_per_frame = len(dyn_vars)
        start = center * channels_per_frame
        return list(range(start, start + channels_per_frame))

    def set_distribute(self):
        self.dist = self.train_args.get('distribute', False)
        if self.dist:
            self.dist_mode = self.train_args.get('distribute_mode', 'DDP')
        if self.dist and self.dist_mode == 'DDP':
            self.local_rank = self.train_args.get('local_rank', 0)
            self.device = torch.device(f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def get_initializer(self, name):
        if name is None:
            return None

        if name == 'xavier_normal':
            init_ = partial(torch.nn.init.xavier_normal_)
        elif name == 'kaiming_uniform':
            init_ = partial(torch.nn.init.kaiming_uniform_)
        elif name == 'kaiming_normal':
            init_ = partial(torch.nn.init.kaiming_normal_)
        return init_

    def apply_init(self, **kwargs):
        initializer = self.get_initializer(self.train_args.get('initializer', None))
        if initializer is not None:
            self.model.apply(initializer)
            self.main_log("Apply {} initializer".format(self.train_args.get('initializer', None)))

    def build_optimizer(self, **kwargs):
        if self.optim_args['optimizer'] == 'Adam':
            optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=self.optim_args['lr'],
                weight_decay=self.optim_args['weight_decay'],
            )
        elif self.optim_args['optimizer'] == 'SGD':
            optimizer = torch.optim.SGD(
                self.model.parameters(),
                lr=self.optim_args['lr'],
                momentum=self.optim_args['momentum'],
                weight_decay=self.optim_args['weight_decay'],
            )
        elif self.optim_args['optimizer'] == 'AdamW':
            optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=self.optim_args['lr'],
                weight_decay=self.optim_args['weight_decay'],
            )
        else:
            raise NotImplementedError("Optimizer {} not implemented".format(self.optim_args['optimizer']))
        return optimizer

    def build_scheduler(self, **kwargs):
        if self.scheduler_args['scheduler'] == 'MultiStepLR':
            scheduler = torch.optim.lr_scheduler.MultiStepLR(
                self.optimizer,
                milestones=self.scheduler_args['milestones'],
                gamma=self.scheduler_args['gamma'],
            )
        elif self.scheduler_args['scheduler'] == 'OneCycleLR':
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=self.optim_args['lr'],
                div_factor=self.scheduler_args['div_factor'],
                final_div_factor=self.scheduler_args['final_div_factor'],
                pct_start=self.scheduler_args['pct_start'],
                steps_per_epoch=self.scheduler_args['steps_per_epoch'],
                epochs=self.train_args['epochs'],
            )
        elif self.scheduler_args['scheduler'] == 'StepLR':
            scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.scheduler_args['step_size'],
                gamma=self.scheduler_args['gamma'],
            )
        else:
            scheduler = None
            if self.scheduler_args['scheduler'] is not None:
                raise NotImplementedError("Scheduler {} not implemented".format(self.scheduler_args['scheduler']))

        return scheduler

    def build_model(self, **kwargs):
        if self.model_name not in _model_dict:
            raise NotImplementedError("Model {} not implemented".format(self.model_name))
        model = _model_dict[self.model_name](self.model_args)
        return model

    def build_loss(self, **kwargs):
        loss_cfg = self.optim_args.get('loss', None)
        if isinstance(loss_cfg, dict):
            return MaskedCompositeSRLoss(loss_cfg)
        loss_fn = MaskedLpLoss(size_average=False)
        return loss_fn

    def build_evaluator(self):
        return MaskedEvaluator(shape=self.data_args['shape'])

    def build_loss_mask(self, base_mask, x, y):
        return build_sparse_loss_mask(
            base_mask,
            x,
            y,
            mode=self.loss_mask_mode,
            observed_mask_channel=self.loss_mask_observed_channel,
            active_threshold=self.loss_active_threshold,
        )

    @staticmethod
    def _parse_batch(batch, default_mask):
        if len(batch) == 2:
            x, y = batch
            return x, y, default_mask, None, None
        if len(batch) == 3:
            x, y, mask_hr = batch
            return x, y, mask_hr, None, None
        if len(batch) == 4:
            x, y, x_seq, y_seq = batch
            return x, y, default_mask, x_seq, y_seq
        if len(batch) == 5:
            x, y, mask_hr, x_seq, y_seq = batch
            return x, y, mask_hr, x_seq, y_seq
        raise ValueError(f"Unexpected batch size {len(batch)}; expected 2, 3, 4, or 5 tensors")

    @staticmethod
    def _temporal_sequence_target_from_y_seq(y_seq):
        if y_seq.ndim != 5:
            raise ValueError(f"Expected y_seq shape [B, T, H, W, C], got {tuple(y_seq.shape)}")
        batch, sequence_length, height, width, channels = y_seq.shape
        return (
            y_seq.permute(0, 2, 3, 1, 4)
            .contiguous()
            .reshape(batch, height, width, sequence_length * channels)
        )

    @staticmethod
    def _temporal_sequence_channels_to_seq(pred, temporal_output_window):
        if pred.ndim != 4:
            raise ValueError(f"Expected prediction shape [B, H, W, C], got {tuple(pred.shape)}")
        if pred.shape[-1] % temporal_output_window != 0:
            raise ValueError(
                "Prediction channels must be divisible by temporal_output_window: "
                f"{pred.shape[-1]} % {temporal_output_window} != 0"
            )
        batch, height, width, channels = pred.shape
        output_channels = channels // temporal_output_window
        return (
            pred.reshape(batch, height, width, temporal_output_window, output_channels)
            .permute(0, 3, 1, 2, 4)
            .contiguous()
        )

    @staticmethod
    def _select_center_temporal_output(pred, temporal_output_window):
        if temporal_output_window <= 1:
            return pred
        pred_seq = BaseTrainer._temporal_sequence_channels_to_seq(
            pred,
            temporal_output_window,
        )
        return pred_seq[:, temporal_output_window // 2]

    def _temporal_output_shape(self, y):
        if self.temporal_output_window <= 1:
            return tuple(y.shape)
        return tuple(y.shape[:-1]) + (y.shape[-1] * self.temporal_output_window,)

    def _temporal_sequence_reconstruction_loss(self, pred_seq, target_seq, x_seq, base_mask):
        if pred_seq.shape != target_seq.shape:
            raise ValueError(
                f"Temporal sequence reconstruction shape mismatch: {pred_seq.shape} != {target_seq.shape}"
            )
        losses = []
        original_observed_channel = self.loss_mask_observed_channel
        temporal_observed_channel = self.temporal_consistency_observed_channel
        try:
            for step in range(pred_seq.shape[1]):
                if isinstance(temporal_observed_channel, (list, tuple)):
                    self.loss_mask_observed_channel = temporal_observed_channel[step]
                else:
                    self.loss_mask_observed_channel = temporal_observed_channel
                loss_mask = self.build_loss_mask(base_mask, x_seq[:, step], target_seq[:, step])
                losses.append(
                    self.loss_fn(
                        pred_seq[:, step],
                        target_seq[:, step],
                        mask=loss_mask,
                        input_tensor=x_seq[:, step],
                        observed_mask_channel=self.loss_mask_observed_channel,
                    )
                )
        finally:
            self.loss_mask_observed_channel = original_observed_channel
        return torch.stack(losses).mean()

    def _temporal_consistency_loss(self, pred_seq, target_seq, x_seq, base_mask):
        if pred_seq.ndim != 5 or target_seq.ndim != 5 or x_seq.ndim != 5:
            raise ValueError(
                "Temporal consistency expects [B, T, H, W, C] tensors, got "
                f"pred={tuple(pred_seq.shape)}, target={tuple(target_seq.shape)}, "
                f"x={tuple(x_seq.shape)}"
            )
        if pred_seq.shape != target_seq.shape:
            raise ValueError(
                f"Temporal prediction/target shape mismatch: {pred_seq.shape} != {target_seq.shape}"
            )
        if pred_seq.shape[1] < 2:
            return pred_seq.new_tensor(0.0)

        pred_dt = pred_seq[:, 1:] - pred_seq[:, :-1]
        target_dt = target_seq[:, 1:] - target_seq[:, :-1]
        losses = []
        original_observed_channel = self.loss_mask_observed_channel
        temporal_observed_channel = getattr(
            self,
            "temporal_consistency_observed_channel",
            original_observed_channel,
        )
        if temporal_observed_channel is not None:
            self.loss_mask_observed_channel = temporal_observed_channel
        try:
            for step in range(pred_seq.shape[1] - 1):
                if isinstance(temporal_observed_channel, (list, tuple)):
                    self.loss_mask_observed_channel = temporal_observed_channel[step]
                left_mask = self.build_loss_mask(base_mask, x_seq[:, step], target_seq[:, step])
                if isinstance(temporal_observed_channel, (list, tuple)):
                    self.loss_mask_observed_channel = temporal_observed_channel[step + 1]
                right_mask = self.build_loss_mask(base_mask, x_seq[:, step + 1], target_seq[:, step + 1])
                diff_mask = left_mask & right_mask
                weights = diff_mask.to(dtype=pred_dt.dtype).expand_as(pred_dt[:, step])
                denom = weights.sum().clamp(min=1.0)
                losses.append((torch.abs(pred_dt[:, step] - target_dt[:, step]) * weights).sum() / denom)
        finally:
            self.loss_mask_observed_channel = original_observed_channel

        return torch.stack(losses).mean() if losses else pred_seq.new_tensor(0.0)

    def _infer_temporal_sequence(self, x_seq, y_seq):
        batch_size, sequence_length = x_seq.shape[:2]
        flat_x = x_seq.reshape(batch_size * sequence_length, *x_seq.shape[2:])
        flat_y = y_seq.reshape(batch_size * sequence_length, *y_seq.shape[2:])
        flat_pred = self.inference(
            flat_x,
            flat_y,
            apply_known_constraint=self.sparse_known_constraint_train,
        )
        return flat_pred.reshape(batch_size, sequence_length, *flat_pred.shape[1:])

    def build_data(self, **kwargs):
        if self.data_args['name'] not in _dataset_dict:
            raise NotImplementedError("Dataset {} not implemented".format(self.data_args['name']))
        dataset = _dataset_dict[self.data_args['name']](self.data_args)
        if self.dist and self.dist_mode == 'DDP':
            self.train_sampler = torch.utils.data.distributed.DistributedSampler(
                dataset.train_dataset,
                shuffle=True,
                drop_last=True,
                )
            # 验证/测试集也使用 DistributedSampler，避免每个 rank 重复处理全部数据
            self.valid_sampler = torch.utils.data.distributed.DistributedSampler(
                dataset.valid_dataset,
                shuffle=False,
                drop_last=False,
                )
            self.test_sampler = torch.utils.data.distributed.DistributedSampler(
                dataset.test_dataset,
                shuffle=False,
                drop_last=False,
                )
            shuffle = False
        else:
            self.train_sampler = None
            self.valid_sampler = None
            self.test_sampler = None
            shuffle = True

        self.train_loader = torch.utils.data.DataLoader(
            dataset.train_dataset,
            batch_size=self.data_args.get('train_batchsize', 10),
            shuffle=shuffle,
            num_workers=self.data_args.get('num_workers', 0),
            sampler=self.train_sampler,
            drop_last=True,
            pin_memory=True)
        self.valid_loader = torch.utils.data.DataLoader(
            dataset.valid_dataset,
            batch_size=self.data_args.get('eval_batchsize', 10),
            shuffle=False,
            num_workers=self.data_args.get('num_workers', 0),
            sampler=self.valid_sampler,
            pin_memory=True)
        self.test_loader = torch.utils.data.DataLoader(
            dataset.test_dataset,
            batch_size=self.data_args.get('eval_batchsize', 10),
            shuffle=False,
            num_workers=self.data_args.get('num_workers', 0),
            sampler=self.test_sampler,
            pin_memory=True)

        self.normalizer = dataset.normalizer
        if (self.temporal_consistency_weight or self.temporal_output_window > 1) and (
            not hasattr(dataset.train_dataset, 'temporal_supervision_indices')
            or dataset.train_dataset.temporal_supervision_indices is None
        ):
            raise ValueError(
                "temporal consistency or sequence output requires data.temporal_supervision_window > 1"
            )

        # 加载陆地掩码（如果数据集提供了 mask）
        if hasattr(dataset, 'mask_hr') and dataset.mask_hr is not None:
            self.mask_hr = dataset.mask_hr.to(self.device)
            self.main_log("Loaded HR mask: {} ocean pixels / {} total".format(
                int(self.mask_hr.sum().item()), self.mask_hr.numel()))
        else:
            self.mask_hr = None

        if hasattr(dataset, 'mask_lr') and dataset.mask_lr is not None:
            self.mask_lr = dataset.mask_lr.to(self.device)
        else:
            self.mask_lr = None

    def _get_state_dict_cpu(self):
        if self.dist and self.dist_mode == 'DDP':
            model_to_save = self.model.module
        elif isinstance(self.model, torch.nn.DataParallel):
            model_to_save = self.model.module
        else:
            model_to_save = self.model
        return {k: v.detach().cpu() for k, v in model_to_save.state_dict().items()}

    def save_ckpt(self, epoch):
        if not os.path.exists(self.saving_path):
            os.makedirs(self.saving_path)
        state_dict_cpu = self._get_state_dict_cpu()

        torch.save({
            'epoch': epoch,
            'model_state_dict': state_dict_cpu,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict() if self.use_amp else None,
        }, os.path.join(self.saving_path, f"model_epoch_{epoch}.pth"))
        if self.ckpt_max is not None and self.ckpt_max > 0:
            ckpt_list = [f for f in os.listdir(self.saving_path) if f.startswith('model_epoch_') and f.endswith('.pth')]
            if len(ckpt_list) > self.ckpt_max:
                ckpt_list.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
                os.remove(os.path.join(self.saving_path, ckpt_list[0]))

    def save_model(self, model_path):
        state_dict_cpu = self._get_state_dict_cpu()
        torch.save(state_dict_cpu, model_path)
        self.main_log("Save model to {}".format(model_path))

    def load_model(self, model_path):
        state = torch.load(model_path, map_location="cpu")
        if self.dist and self.dist_mode == 'DDP':
            model_to_load = self.model.module
        elif isinstance(self.model, torch.nn.DataParallel):
            model_to_load = self.model.module
        else:
            model_to_load = self.model
        if hasattr(model_to_load, 'prepare_state_dict_load'):
            model_to_load.prepare_state_dict_load(
                state,
                data_args=self.data_args,
                device=self.device,
            )
        model_to_load.load_state_dict(state)
        self.main_log("Load model from {}".format(model_path))

    def load_ckpt(self, ckpt_path):
        state = torch.load(ckpt_path, map_location="cpu")
        if 'model_state_dict' in state:
            if isinstance(self.model, DDP):
                model_to_load = self.model.module
            elif isinstance(self.model, torch.nn.DataParallel):
                model_to_load = self.model.module
            else:
                model_to_load = self.model
            model_state = state['model_state_dict']
            if hasattr(model_to_load, 'prepare_state_dict_load'):
                model_to_load.prepare_state_dict_load(
                    model_state,
                    data_args=self.data_args,
                    device=self.device,
                )
            model_to_load.load_state_dict(model_state)
        if 'optimizer_state_dict' in state:
            self.optimizer.load_state_dict(state['optimizer_state_dict'])
            # ✅ 强制把optimizer中的状态迁移到GPU
            for state_tensor in self.optimizer.state.values():
                for k, v in state_tensor.items():
                    if isinstance(v, torch.Tensor):
                        state_tensor[k] = v.to(self.device)
        if 'scheduler_state_dict' in state and self.scheduler is not None:
            self.scheduler.load_state_dict(state['scheduler_state_dict'])
        if 'scaler_state_dict' in state and state['scaler_state_dict'] is not None and self.use_amp:
            self.scaler.load_state_dict(state['scaler_state_dict'])
        self.start_epoch = state.get('epoch', 0) + 1
        self.main_log("Load checkpoint from {}, epoch {}".format(ckpt_path, state.get('epoch', 'N/A')))

    def check_main_process(self):
        if self.dist is False:
            return True
        if self.dist_mode == 'DP':
            return True
        if self.local_rank == 0:
            return True
        return False

    def main_log(self, msg):
        if self.check_main_process():
            self.logger(msg)

    def _log_json_event(self, event_type: str, **data):
        """输出结构化 JSON 日志事件

        事件通过 stdout 发出 __event__JSON__event__ 标记，
        由 TypeScript 进程管理器解析。
        tqdm 默认渲染到 stderr，stdout 与其不冲突，无需重定向。

        - training_error: 任何 rank 都输出（崩溃可能在非主进程）
        - 其他事件: 仅主进程输出（避免多卡重复）
        """
        event = {
            "event": event_type,
            "timestamp": datetime.now().isoformat(),
            **data
        }
        json_str = f"__event__{json.dumps(event, ensure_ascii=False)}__event__"
        if event_type == "training_error":
            # 错误事件：所有 rank 都输出（崩溃可能发生在任意 rank）
            print(json_str, flush=True)
        elif self.check_main_process():
            # 普通事件：仅主进程输出
            print(json_str, flush=True)

    def process(self, **kwargs):
        training_start_time = datetime.now()
        self.main_log("Start training")
        self._current_epoch = None
        self._batch_bar = None
        _is_main = self.check_main_process()
        _ew = len(str(self.epochs))  # epoch 数字宽度，用于对齐

        try:
            # 训练开始事件
            self._log_json_event(
                "training_start",
                model_name=self.model_name,
                model_params=sum(p.numel() for p in self.model.parameters()) / 1e6,
                dataset_name=self.data,
                train_samples=len(self.train_loader.dataset),
                valid_samples=len(self.valid_loader.dataset),
                test_samples=len(self.test_loader.dataset),
                total_epochs=self.epochs,
                batch_size=self.data_args.get('train_batchsize', 10),
                learning_rate=self.optim_args['lr'],
                optimizer=self.optim_args['optimizer'],
                patience=self.patience,
                eval_freq=self.eval_freq,
                device=str(self.device),
                distribute=self.dist,
                distribute_mode=getattr(self, 'dist_mode', None),
                mask_hr_info={
                    "ocean_pixels": int(self.mask_hr.sum().item()) if self.mask_hr is not None else None,
                    "total_pixels": self.mask_hr.numel() if self.mask_hr is not None else None,
                } if self.mask_hr is not None else None,
            )

            best_epoch = 0
            best_metrics = None
            best_path = os.path.join(self.saving_path, "best_model.pth")
            counter = 0
            early_stopped = False
            epoch_history = []

            if dist.is_initialized():
                dist.barrier()

            # 外层 epoch 进度条（贯穿整个训练，leave=True 保留在终端）
            epoch_bar = tqdm(
                total=self.epochs - self.start_epoch,
                desc="Epochs",
                unit="ep",
                leave=True,
                dynamic_ncols=True,
                disable=not _is_main,
            )

            # logging_redirect_tqdm 使 logging.info() 通过 tqdm.write() 输出，避免破坏进度条
            with logging_redirect_tqdm():
                if _is_main:
                    n_train = len(self.train_loader.dataset)
                    n_valid = len(self.valid_loader.dataset)
                    n_test  = len(self.test_loader.dataset)
                    tqdm.write(
                        f"\n{'═' * 56}\n"
                        f"  {self.model_name}"
                        f"  ·  train {n_train}  ·  val {n_valid}  ·  test {n_test}\n"
                        f"{'═' * 56}"
                    )

                for epoch in range(self.start_epoch, self.epochs):
                    self._current_epoch = epoch
                    ep_label = f"[{epoch + 1:>{_ew}d}/{self.epochs}]"

                    # 内层 batch 进度条（每个 epoch 结束后自动消失，leave=False）
                    _orig_loader = self.train_loader
                    if _is_main:
                        self._batch_bar = tqdm(
                            _orig_loader,
                            desc=f"{ep_label} train",
                            leave=False,
                            dynamic_ncols=True,
                        )
                        self.train_loader = self._batch_bar
                    else:
                        self._batch_bar = None

                    try:
                        train_loss_record = self.train(epoch)
                    finally:
                        self.train_loader = _orig_loader
                        if self._batch_bar is not None:
                            self._batch_bar.close()
                        self._batch_bar = None

                    lr = self.optimizer.param_groups[0]["lr"]
                    train_dict = train_loss_record.to_dict()
                    elapsed = train_loss_record.elapsed()

                    # epoch 训练摘要（tqdm.write 不会破坏进度条位置）
                    if _is_main:
                        metrics_str = "  ".join(f"{k}={v:.4f}" for k, v in train_dict.items())
                        tqdm.write(f"{ep_label}  train  {metrics_str}  lr={lr:.2e}  t={elapsed:.1f}s")

                    # 更新外层 epoch bar postfix
                    train_loss_val = next(iter(train_dict.values())) if train_dict else 0.0
                    epoch_bar.set_postfix({"loss": f"{train_loss_val:.4f}", "lr": f"{lr:.2e}"}, refresh=False)
                    epoch_bar.update(1)

                    # 结构化事件
                    self._log_json_event("epoch_train", epoch=epoch, metrics=train_dict, lr=lr)

                    if _is_main and self.wandb:
                        wandb.log(train_dict)

                    if _is_main and self.saving_ckpt and (epoch + 1) % self.ckpt_freq == 0:
                        self.save_ckpt(epoch)
                        tqdm.write(f"{ep_label}  ckpt saved → {self.saving_path}")

                    if (epoch + 1) % self.eval_freq == 0:
                        valid_loss_record = self.evaluate(split="valid")
                        valid_metrics = valid_loss_record.to_dict()

                        is_best = not best_metrics or valid_metrics['valid_loss'] < best_metrics['valid_loss']
                        self._log_json_event("epoch_valid", epoch=epoch, metrics=valid_metrics, is_best=is_best)

                        epoch_history.append({
                            "epoch": epoch,
                            "train_loss": train_dict.get('train_loss'),
                            "valid_metrics": valid_metrics,
                        })

                        if _is_main:
                            val_str = "  ".join(f"{k}={v:.4f}" for k, v in valid_metrics.items())
                            best_mark = "  ★ best" if is_best else ""
                            tqdm.write(f"{ep_label}  valid  {val_str}{best_mark}")

                        if _is_main and self.wandb:
                            wandb.log(valid_metrics)

                        if is_best:
                            counter = 0
                            best_epoch = epoch
                            best_metrics = valid_metrics
                            # 更新 epoch bar 显示 val loss
                            val_loss_val = next(iter(valid_metrics.values())) if valid_metrics else 0.0
                            epoch_bar.set_postfix(
                                {"loss": f"{train_loss_val:.4f}", "val": f"{val_loss_val:.4f}", "best": f"{epoch + 1}"},
                                refresh=False,
                            )
                            if _is_main and self.saving_best:
                                self.save_model(best_path)
                        elif self.patience != -1:
                            counter += 1
                            if counter >= self.patience:
                                early_stopped = True
                                tqdm.write(f"{ep_label}  early stop (patience={self.patience})")
                                self._log_json_event("early_stop", epoch=epoch, patience=self.patience)
                                if not self.dist:
                                    break
                                stop_flag = torch.tensor(0, device=self.device)
                                if _is_main and self.patience != -1 and counter >= self.patience:
                                    stop_flag += 1
                                if self.dist and dist.is_initialized():
                                    dist.broadcast(stop_flag, src=0)
                                if stop_flag.item() > 0:
                                    break

            epoch_bar.close()

            if _is_main:
                total_sec = (datetime.now() - training_start_time).total_seconds()
                h, rem = divmod(int(total_sec), 3600)
                m, s = divmod(rem, 60)
                tqdm.write(
                    f"\n{'═' * 56}\n"
                    f"  完成  best_epoch={best_epoch + 1}  总耗时={h}h {m}m {s}s\n"
                    f"{'═' * 56}\n"
                )

            self.main_log("Optimization Finished!")

            if _is_main and not best_metrics:
                self.save_model(best_path)

            if self.dist and dist.is_initialized():
                dist.barrier()

            self.load_model(best_path)

            # 保存测试集前几条样本的 LR/SR/HR 用于可视化对比
            self._save_test_samples(num_samples=2)

            valid_loss_record = self.evaluate(split="valid")
            self.main_log("Valid metrics: {}".format(valid_loss_record))
            self._log_json_event("final_valid", metrics=valid_loss_record.to_dict(), best_epoch=best_epoch)

            test_loss_record = self.evaluate(split="test")
            self.main_log("Test metrics: {}".format(test_loss_record))
            self._log_json_event("final_test", metrics=test_loss_record.to_dict(), best_epoch=best_epoch)

            # 训练结束事件
            training_end_time = datetime.now()
            training_duration = (training_end_time - training_start_time).total_seconds()
            actual_epochs = epoch + 1 if 'epoch' in locals() else self.epochs
            self._log_json_event(
                "training_end",
                training_duration_seconds=training_duration,
                actual_epochs=actual_epochs,
                best_epoch=best_epoch,
                early_stopped=early_stopped,
                final_valid_metrics=valid_loss_record.to_dict(),
                final_test_metrics=test_loss_record.to_dict(),
            )

            if _is_main and self.wandb:
                wandb.run.summary["best_epoch"] = best_epoch
                wandb.run.summary.update(test_loss_record.to_dict())
                wandb.finish()

            if self.dist and dist.is_initialized():
                dist.barrier()
        except Exception as e:
            if 'epoch_bar' in locals():
                epoch_bar.close()
            import traceback
            tb = traceback.format_exc()
            error_type = type(e).__name__
            self.main_log(f"[FATAL] Training crashed: {error_type}: {e}")
            self.main_log(tb)
            self._log_json_event(
                "training_error",
                error_type=error_type,
                error_message=str(e),
                traceback=tb,
                epoch=getattr(self, '_current_epoch', None),
            )
            raise

    def train(self, epoch, **kwargs):
        loss_record = LossRecord(["train_loss"])
        if self.train_sampler is not None:
            self.train_sampler.set_epoch(epoch)
        self.model.train()
        for i, batch in enumerate(self.train_loader):
            x, y, mask_hr, x_seq, y_seq = self._parse_batch(batch, self.mask_hr)
            if mask_hr is not None:
                mask_hr = mask_hr.to(self.device, non_blocking=True)
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            if x_seq is not None:
                x_seq = x_seq.to(self.device, non_blocking=True)
                y_seq = y_seq.to(self.device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=self.use_amp):
                if self.temporal_output_window > 1 and x_seq is not None and y_seq is not None:
                    if y_seq.shape[1] != self.temporal_output_window:
                        raise ValueError(
                            "temporal_output_window must match y_seq length: "
                            f"{self.temporal_output_window} != {y_seq.shape[1]}"
                        )
                    sequence_target = self._temporal_sequence_target_from_y_seq(y_seq)
                    sequence_pred = self.inference(
                        x,
                        sequence_target,
                        apply_known_constraint=self.sparse_known_constraint_train,
                        output_shape=sequence_target.shape,
                    )
                    pred_seq = self._temporal_sequence_channels_to_seq(
                        sequence_pred,
                        self.temporal_output_window,
                    )
                    y_pred = pred_seq[:, self.temporal_output_window // 2]
                    loss = self._temporal_sequence_reconstruction_loss(
                        pred_seq,
                        y_seq,
                        x_seq,
                        mask_hr,
                    )
                    if self.temporal_consistency_weight:
                        loss = loss + self.temporal_consistency_weight * self._temporal_consistency_loss(
                            pred_seq,
                            y_seq,
                            x_seq,
                            mask_hr,
                        )
                elif self.temporal_consistency_weight and x_seq is not None and y_seq is not None:
                    pred_seq = self._infer_temporal_sequence(x_seq, y_seq)
                    center_index = pred_seq.shape[1] // 2
                    y_pred = pred_seq[:, center_index]
                    loss_mask = self.build_loss_mask(mask_hr, x, y)
                    loss = self.loss_fn(
                        y_pred,
                        y,
                        mask=loss_mask,
                        input_tensor=x,
                        observed_mask_channel=self.loss_mask_observed_channel,
                    )
                    loss = loss + self.temporal_consistency_weight * self._temporal_consistency_loss(
                        pred_seq,
                        y_seq,
                        x_seq,
                        mask_hr,
                    )
                elif self.gradient_checkpointing:
                    y_pred = torch.utils.checkpoint.checkpoint(
                        lambda xi, yi: self.inference(
                            xi,
                            yi,
                            apply_known_constraint=self.sparse_known_constraint_train,
                        ),
                        x,
                        y,
                        use_reentrant=False,
                    )
                    loss_mask = self.build_loss_mask(mask_hr, x, y)
                    loss = self.loss_fn(
                        y_pred,
                        y,
                        mask=loss_mask,
                        input_tensor=x,
                        observed_mask_channel=self.loss_mask_observed_channel,
                    )
                else:
                    y_pred = self.inference(
                        x,
                        y,
                        apply_known_constraint=self.sparse_known_constraint_train,
                    )
                    loss_mask = self.build_loss_mask(mask_hr, x, y)
                    loss = self.loss_fn(
                        y_pred,
                        y,
                        mask=loss_mask,
                        input_tensor=x,
                        observed_mask_channel=self.loss_mask_observed_channel,
                    )
            if self.nan_guard and not torch.isfinite(loss).all():
                raise FloatingPointError(
                    f"Non-finite training loss at epoch={epoch}, batch={i}: {loss.item()}"
                )
            loss_record.update({"train_loss": loss.sum().item()}, n=x.size(0))
            loss = loss.mean()
            # 实时更新内层 batch 进度条的 loss 显示
            if self._batch_bar is not None:
                self._batch_bar.set_postfix(
                    {"loss": f"{loss_record.to_dict()['train_loss']:.4f}"}, refresh=False
                )
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            if self.grad_clip is not None:
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.grad_clip))
            self.scaler.step(self.optimizer)
            self.scaler.update()

        if self.scheduler is not None:
            self.scheduler.step()
        return loss_record

    def _pad_to_divisible(self, x, divisor, channel_last=True):
        """Pad 张量到能被 divisor 整除的尺寸（reflect 模式）。

        Args:
            x: 输入张量
            divisor: 整除因子
            channel_last: True=[B,H,W,C], False=[B,C,H,W]

        Returns:
            (padded_x, orig_h, orig_w)
        """
        if divisor <= 1:
            if channel_last:
                return x, x.shape[1], x.shape[2]
            else:
                return x, x.shape[2], x.shape[3]
        if channel_last:  # [B, H, W, C]
            h, w = x.shape[1], x.shape[2]
            pad_h = (divisor - h % divisor) % divisor
            pad_w = (divisor - w % divisor) % divisor
            if pad_h or pad_w:
                x = x.permute(0, 3, 1, 2)  # -> [B,C,H,W]
                x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
                x = x.permute(0, 2, 3, 1)  # -> [B,H+pad,W+pad,C]
        else:  # [B, C, H, W]
            h, w = x.shape[2], x.shape[3]
            pad_h = (divisor - h % divisor) % divisor
            pad_w = (divisor - w % divisor) % divisor
            if pad_h or pad_w:
                x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
        return x, h, w

    def _crop_to_original(self, x, h, w, channel_last=True):
        """Crop 张量回原始尺寸。

        Args:
            x: padded 张量
            h: 原始高度
            w: 原始宽度
            channel_last: True=[B,H,W,C], False=[B,C,H,W]
        """
        if channel_last:  # [B, H, W, C]
            return x[:, :h, :w, :]
        else:  # [B, C, H, W]
            return x[:, :, :h, :w]

    def inference(self, x, y, apply_known_constraint=True, output_shape=None, **kwargs):
        x_input = x
        x, orig_h, orig_w = self._pad_to_divisible(x, self.model_divisor, channel_last=True)
        result = self.model(x)
        target_shape = tuple(output_shape or y.shape)
        result = self._crop_to_original(result, target_shape[1], target_shape[2], channel_last=True)
        if tuple(result.shape) != target_shape:
            if result.numel() != int(np.prod(target_shape)):
                raise ValueError(
                    f"Model output shape {tuple(result.shape)} cannot be reshaped to {target_shape}"
                )
            result = result.reshape(target_shape)
        if self.residual_learning:
            result = result + build_hr_bicubic_baseline(
                x_input,
                target_shape=target_shape,
                normalizer=self.normalizer,
                source_channels=self.residual_source_channels,
            )
        if self.sparse_known_constraint and apply_known_constraint:
            result = apply_sparse_known_constraint(
                result,
                x_input,
                observed_value_channels=self.sparse_known_value_channels,
                mask_channel=self.sparse_known_mask_channel,
            )
        return result

    def evaluate(self, split="valid", **kwargs):
        if split == "valid":
            eval_loader = self.valid_loader
        elif split == "test":
            eval_loader = self.test_loader
        else:
            raise ValueError("split must be 'valid' or 'test'")

        # 释放训练阶段留下的碎片化 CUDA 缓存
        # 验证（尤其是扩散模型采样）需要大块连续显存，碎片化会导致 OOM
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        loss_record = self.evaluator.init_record(["{}_loss".format(split)])
        self.model.eval()
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=self.use_amp):
            for batch in eval_loader:
                x, y, mask_patch, _, _ = self._parse_batch(batch, self.mask_hr)
                if mask_patch is not None:
                    mask_patch = mask_patch.to(self.device, non_blocking=True)
                x = x.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)
                y_pred = self.inference(
                    x,
                    y,
                    output_shape=self._temporal_output_shape(y),
                    **kwargs,
                )
                y_pred = self._select_center_temporal_output(
                    y_pred,
                    self.temporal_output_window,
                )
                # normalizer 可能是 dict {'hr': ..., 'lr': ...} 或单个对象
                _norm = self.normalizer['hr'] if isinstance(self.normalizer, dict) else self.normalizer
                # Patch 模式下 PGN 的 mean/std 形状是全图空间维度，与 patch 维度不匹配
                # 此时在归一化空间中计算 metrics（仍然有效，因为值域一致）
                # 全图模式下正常 decode 回原始数据空间
                if not self.patch_mode and _norm is not None:
                    y_pred = _norm.decode(y_pred)
                    y = _norm.decode(y)
                # 逐 batch 计算 loss 和指标，避免在 GPU 上累积全部验证结果
                loss_mask = self.build_loss_mask(mask_patch, x, y)
                batch_loss = self.loss_fn(
                    y_pred,
                    y,
                    mask=loss_mask,
                    input_tensor=x,
                    observed_mask_channel=self.loss_mask_observed_channel,
                )
                loss_record.update({"{}_loss".format(split): batch_loss.item()})
                self.evaluator(y_pred, y, record=loss_record, mask=loss_mask)
                del y_pred, batch_loss  # 立即释放显存
        if self.dist and dist.is_initialized():
            loss_record.dist_reduce()
        return loss_record

    @staticmethod
    def _full_coverage_positions(H, W, ps, overlap=0.5):
        """生成确保全覆盖的 patch 位置列表（一致重叠步进）。

        使用固定 stride = ps * (1 - overlap) 的滑窗，使全图各处重叠一致，
        尾部对齐末尾以保证全覆盖。配合 _reconstruct_full_image 的余弦窗
        加权融合，可消除扩散模型逐 patch 独立采样带来的接缝/模糊带。

        Args:
            H: 全图高度
            W: 全图宽度
            ps: patch 尺寸
            overlap: 相邻 patch 的重叠比例 (0~1)，默认 0.5（stride=ps/2）

        Returns:
            list of (top, left) 元组
        """
        stride = max(1, int(round(ps * (1.0 - overlap))))

        def _axis_positions(length, size, step):
            if length <= size:
                return [0]
            pos = list(range(0, length - size + 1, step))
            # 尾部对齐：确保覆盖到边界
            if pos[-1] + size < length:
                pos.append(length - size)
            return sorted(set(pos))

        rows = _axis_positions(H, ps, stride)
        cols = _axis_positions(W, ps, stride)
        return [(r, c) for r in rows for c in cols]

    @staticmethod
    def _patch_blend_window(ps, device=None, dtype=torch.float32):
        """生成 patch 融合用的 2D 余弦（Hann）窗权重 [ps, ps, 1]。

        中心权重高、边缘权重趋近 0，使重叠区平滑过渡，消除硬接缝。
        用 clamp 保证边缘非零，避免全覆盖时某像素总权重为 0。
        """
        w1d = torch.hann_window(ps, periodic=False, device=device, dtype=dtype)
        w1d = w1d.clamp(min=1e-3)
        win = torch.outer(w1d, w1d).unsqueeze(-1)  # [ps, ps, 1]
        return win

    def _reconstruct_full_image(
        self,
        sample_idx,
        split='test',
        return_temporal_sequence=False,
    ):
        """对单个时间步做全图 SR 重建（patch 拼接 + 反归一化）。

        绕过 DataLoader 的 patch 裁剪，直接从 dataset 取全图数据，
        切成全覆盖 patch → 逐 patch 推理 → 重叠平均拼接 → decode 反归一化。

        Args:
            sample_idx: 时间步索引（在原始样本序列中的位置）
            split: 数据集 split（默认 'test'）

        Returns:
            dict with keys 'lr', 'sr', 'hr' — numpy arrays in physical value space
                lr: [h, w, C], sr: [H, W, C], hr: [H, W, C]

            When ``return_temporal_sequence=True`` for a temporal-output model,
            the dictionary additionally contains ``sr_sequence`` and
            ``hr_sequence`` with shape [T, H, W, C], plus ``target_indices``
            identifying the source dataset sample for each output slot.  The
            default remains the historical center-frame-only result.
        """
        dataset = self.test_loader.dataset

        temporal_output_window = int(self.temporal_output_window)
        if return_temporal_sequence and temporal_output_window <= 1:
            raise ValueError(
                "return_temporal_sequence requires temporal_output_window > 1"
            )
        if return_temporal_sequence:
            temporal_indices = getattr(dataset, "temporal_supervision_indices", None)
            if temporal_indices is None:
                raise ValueError(
                    "return_temporal_sequence requires temporal supervision indices"
                )
            target_indices = temporal_indices[int(sample_idx)].detach().cpu().tolist()
            if len(target_indices) != temporal_output_window:
                raise ValueError(
                    "Temporal supervision/output windows differ: "
                    f"{len(target_indices)} != {temporal_output_window}"
                )
            y_full_sequence = dataset.y[target_indices]
        else:
            target_indices = None
            y_full_sequence = None

        # 1. 拿到全图数据（归一化后的张量）
        x_full = dataset.x[sample_idx]   # [h, w, C]
        y_full = dataset.y[sample_idx]   # [H, W, C]

        H, W, C = y_full.shape
        ps = dataset.patch_size
        scale = dataset.scale

        # 2. 计算全覆盖 grid
        positions = self._full_coverage_positions(H, W, ps)

        # 3. 批量 patch 推理，余弦窗加权累加到全图画布
        if return_temporal_sequence:
            canvas_sum = torch.zeros(temporal_output_window, H, W, C)
        else:
            canvas_sum = torch.zeros(H, W, C)
        canvas_wgt = torch.zeros(H, W, 1)
        blend_win = self._patch_blend_window(ps)  # [ps, ps, 1]

        # 批量处理patch，batch_size=128
        batch_size = 128
        n_patches = len(positions)

        for batch_start in range(0, n_patches, batch_size):
            batch_end = min(batch_start + batch_size, n_patches)
            batch_positions = positions[batch_start:batch_end]

            # 准备batch数据
            x_batch_list = []
            y_batch_list = []

            for (top, left) in batch_positions:
                # 裁剪 HR patch
                y_patch = y_full[top:top+ps, left:left+ps, :]

                # 推导对应的 LR patch 坐标
                lr_ps = ps // scale
                lr_top = top // scale
                lr_left = left // scale
                x_patch = x_full[lr_top:lr_top+lr_ps, lr_left:lr_left+lr_ps, :]
                if hasattr(dataset, "_append_condition_channels"):
                    x_patch = dataset._append_condition_channels(
                        x_patch,
                        sample_idx,
                        lr_top,
                        lr_left,
                    )

                x_batch_list.append(x_patch)
                y_batch_list.append(y_patch)

            # 堆叠成batch [B, ...]
            x_batch = torch.stack(x_batch_list).to(self.device)
            y_batch = torch.stack(y_batch_list).to(self.device)

            # 批量推理
            with torch.amp.autocast('cuda', enabled=self.use_amp):
                y_pred = self.inference(
                    x_batch,
                    y_batch,
                    output_shape=(
                        y_batch.shape[0],
                        y_batch.shape[1],
                        y_batch.shape[2],
                        y_batch.shape[3] * temporal_output_window,
                    )
                    if return_temporal_sequence
                    else self._temporal_output_shape(y_batch),
                )
                if return_temporal_sequence:
                    y_pred = self._temporal_sequence_channels_to_seq(
                        y_pred,
                        temporal_output_window,
                    )
                else:
                    y_pred = self._select_center_temporal_output(
                        y_pred,
                        self.temporal_output_window,
                    )

            # 将每个patch累加到画布
            for idx, (top, left) in enumerate(batch_positions):
                if return_temporal_sequence:
                    patch_pred = y_pred[idx].cpu().float()  # [T, ps, ps, C]
                    canvas_sum[:, top:top+ps, left:left+ps, :] += (
                        patch_pred * blend_win.unsqueeze(0)
                    )
                else:
                    patch_pred = y_pred[idx].cpu().float()  # [ps, ps, C]
                    canvas_sum[top:top+ps, left:left+ps, :] += patch_pred * blend_win
                canvas_wgt[top:top+ps, left:left+ps, :] += blend_win

        # 4. 归一化权重（加权平均）
        if return_temporal_sequence:
            sr_full = canvas_sum / canvas_wgt.unsqueeze(0).clamp(min=1e-6)
        else:
            sr_full = canvas_sum / canvas_wgt.clamp(min=1e-6)

        # 5. decode 反归一化（全图尺寸，PGN 维度匹配）
        norm_hr = self.normalizer.get('hr') if isinstance(self.normalizer, dict) else self.normalizer
        norm_lr = self.normalizer.get('lr') if isinstance(self.normalizer, dict) else self.normalizer

        if norm_hr is not None:
            if return_temporal_sequence:
                # Treat time as a temporary batch dimension so PGN's [H*W,C]
                # statistics broadcast correctly.
                sr_dec_sequence = norm_hr.decode(sr_full)
                hr_dec_sequence = norm_hr.decode(y_full_sequence)
                sr_dec = sr_dec_sequence[temporal_output_window // 2]
                hr_dec = hr_dec_sequence[temporal_output_window // 2]
            else:
                sr_dec = norm_hr.decode(sr_full.unsqueeze(0)).squeeze(0)  # [H, W, C]
                hr_dec = norm_hr.decode(y_full.unsqueeze(0)).squeeze(0)
        else:
            if return_temporal_sequence:
                sr_dec_sequence = sr_full
                hr_dec_sequence = y_full_sequence
                sr_dec = sr_dec_sequence[temporal_output_window // 2]
                hr_dec = hr_dec_sequence[temporal_output_window // 2]
            else:
                sr_dec = sr_full
                hr_dec = y_full

        if norm_lr is not None:
            lr_dec = norm_lr.decode(x_full.unsqueeze(0)).squeeze(0)   # [h, w, C]
        else:
            lr_dec = x_full

        result = {
            'lr': lr_dec.cpu().float().numpy(),   # [h, w, C] 物理值
            'sr': sr_dec.cpu().float().numpy(),   # [H, W, C] 物理值
            'hr': hr_dec.cpu().float().numpy(),   # [H, W, C] 物理值
        }
        if return_temporal_sequence:
            result.update(
                {
                    'sr_sequence': sr_dec_sequence.cpu().float().numpy(),
                    'hr_sequence': hr_dec_sequence.cpu().float().numpy(),
                    'target_indices': np.asarray(target_indices, dtype=np.int64),
                }
            )
        return result

    def _save_test_samples(self, num_samples=2):
        """保存测试集前 num_samples 条样本的 LR / SR / HR 数据用于可视化。

        patch_mode=True 时使用全图重建（patch 拼接 + 反归一化），
        输出为物理值全图而非裁剪的归一化 patch。

        输出文件: {saving_path}/test_samples.npz
        包含:
            lr  - 低分辨率输入 [N, H_lr, W_lr, C]  物理值
            sr  - 模型推理输出 [N, H_hr, W_hr, C]  物理值
            hr  - 高分辨率真值 [N, H_hr, W_hr, C]  物理值
            mask_hr - (可选) 陆地掩码 [1, H_hr, W_hr, 1]
        """
        if not self.check_main_process():
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.model.eval()
        saved_lr, saved_sr, saved_hr = [], [], []

        dataset = self.test_loader.dataset
        # 真实样本数（patch 模式下 len(dataset) 是 patch 总数）
        if self.patch_mode and hasattr(dataset, '_grid_positions') and dataset._grid_positions is not None:
            n_real_samples = len(dataset.x)
        else:
            n_real_samples = len(dataset)
        actual_num = min(num_samples, n_real_samples)

        with torch.no_grad():
            if self.patch_mode:
                # 全图重建模式：逐样本 patch 拼接 + 反归一化
                for i in range(actual_num):
                    result = self._reconstruct_full_image(i)
                    saved_lr.append(result['lr'])
                    saved_sr.append(result['sr'])
                    saved_hr.append(result['hr'])
            else:
                # 全图训练模式：直接 decode
                count = 0
                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    for batch in self.test_loader:
                        x, y, _, _, _ = self._parse_batch(batch, self.mask_hr)

                        x = x.to(self.device, non_blocking=True)
                        y = y.to(self.device, non_blocking=True)
                        y_pred = self.inference(
                            x,
                            y,
                            output_shape=self._temporal_output_shape(y),
                        )
                        y_pred = self._select_center_temporal_output(
                            y_pred,
                            self.temporal_output_window,
                        )

                        _norm_hr = self.normalizer.get('hr') if isinstance(self.normalizer, dict) else self.normalizer
                        _norm_lr = self.normalizer.get('lr') if isinstance(self.normalizer, dict) else self.normalizer

                        if _norm_hr is not None:
                            y_pred_dec = _norm_hr.decode(y_pred)
                            y_dec = _norm_hr.decode(y)
                        else:
                            y_pred_dec = y_pred
                            y_dec = y

                        if _norm_lr is not None:
                            x_dec = _norm_lr.decode(x)
                        else:
                            x_dec = x

                        bs = x.size(0)
                        for i in range(bs):
                            if count >= actual_num:
                                break
                            saved_lr.append(x_dec[i].detach().cpu().float().numpy())
                            saved_sr.append(y_pred_dec[i].detach().cpu().float().numpy())
                            saved_hr.append(y_dec[i].detach().cpu().float().numpy())
                            count += 1
                        if count >= actual_num:
                            break

        save_data = {
            'lr': np.array(saved_lr),
            'sr': np.array(saved_sr),
            'hr': np.array(saved_hr),
        }

        # 保存全图 mask（不再保存 per-patch mask）
        if self.mask_hr is not None:
            save_data['mask_hr'] = self.mask_hr.cpu().numpy()  # [1, H, W, 1]

        # 保存元数据（经纬度、文件名、变量名）— 使用全图坐标
        test_ds = self.test_loader.dataset
        if hasattr(test_ds, 'get_meta'):
            # patch_idx=None 使其返回全图坐标：直接用 sample_idx=0
            # 对于 patch 模式，传 idx=0 并手动获取全图元数据
            if self.patch_mode:
                # 直接访问 dataset 的全图属性，绕过 patch 裁剪
                if test_ds.lon_hr is not None:
                    save_data['lon_hr'] = test_ds.lon_hr
                if test_ds.lat_hr is not None:
                    save_data['lat_hr'] = test_ds.lat_hr
                if test_ds.lon_lr is not None:
                    save_data['lon_lr'] = test_ds.lon_lr
                if test_ds.lat_lr is not None:
                    save_data['lat_lr'] = test_ds.lat_lr
                if test_ds.dyn_vars is not None:
                    save_data['dyn_vars'] = np.array(test_ds.dyn_vars)
                if test_ds.filenames is not None and len(test_ds.filenames) > 0:
                    save_data['filename'] = np.array(test_ds.filenames[0])
            else:
                meta = test_ds.get_meta(0)
                if meta['lon_hr'] is not None:
                    save_data['lon_hr'] = meta['lon_hr']
                if meta['lat_hr'] is not None:
                    save_data['lat_hr'] = meta['lat_hr']
                if meta['lon_lr'] is not None:
                    save_data['lon_lr'] = meta['lon_lr']
                if meta['lat_lr'] is not None:
                    save_data['lat_lr'] = meta['lat_lr']
                if meta['dyn_vars'] is not None:
                    save_data['dyn_vars'] = np.array(meta['dyn_vars'])
                if meta['filename'] is not None:
                    save_data['filename'] = np.array(meta['filename'])

        save_path = os.path.join(self.saving_path, 'test_samples.npz')
        np.savez(save_path, **save_data)
        self.main_log("Saved {} test samples (LR/SR/HR) to {}".format(actual_num, save_path))

    def predict(self, output_dir=None):
        """对测试集执行全图推理，保存 SR 输出到 NPY 文件。

        patch_mode=True 时使用全图重建（patch 拼接 + 反归一化），
        否则直接推理全图。所有输出为物理值空间。

        输出结构化事件供 TypeScript 进程管理器感知：
        - predict_start: 推理启动（TypeScript waitForEvent 等待此事件）
        - predict_progress: 逐样本进度
        - predict_end: 推理完成
        - training_error + phase="predict": 异常时

        Args:
            output_dir: 输出目录，默认 {saving_path}/predictions/
        """
        if not self.check_main_process():
            return
        output_dir = output_dir or os.path.join(self.saving_path, 'predictions')
        os.makedirs(output_dir, exist_ok=True)

        dataset = self.test_loader.dataset
        # 真实样本数（patch 模式下 len(dataset) 是 patch 总数，需要用原始样本数）
        n_samples = len(dataset.x)

        try:
            # 发射 predict_start 事件（TypeScript 等待此事件确认启动成功）
            self._log_json_event("predict_start",
                n_samples=n_samples, output_dir=output_dir,
                patch_mode=self.patch_mode, model_name=self.model_name)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.model.eval()
            saved_files = []

            with torch.no_grad():
                for i in range(n_samples):
                    if self.patch_mode:
                        result = self._reconstruct_full_image(i)
                    else:
                        # 全图模式直接推理
                        x = dataset.x[i]   # [h, w, C]
                        y = dataset.y[i]   # [H, W, C]
                        x_b = x.unsqueeze(0).to(self.device)
                        y_b = y.unsqueeze(0).to(self.device)
                        with torch.amp.autocast('cuda', enabled=self.use_amp):
                            y_pred = self.inference(
                                x_b,
                                y_b,
                                output_shape=self._temporal_output_shape(y_b),
                            )
                            y_pred = self._select_center_temporal_output(
                                y_pred,
                                self.temporal_output_window,
                            )

                        norm_hr = self.normalizer.get('hr') if isinstance(self.normalizer, dict) else self.normalizer
                        if norm_hr is not None:
                            sr_dec = norm_hr.decode(y_pred).squeeze(0).cpu().float().numpy()
                            hr_dec = norm_hr.decode(y_b).squeeze(0).cpu().float().numpy()
                        else:
                            sr_dec = y_pred.squeeze(0).cpu().float().numpy()
                            hr_dec = y_b.squeeze(0).cpu().float().numpy()
                        result = {'sr': sr_dec, 'hr': hr_dec}

                    # 保存
                    fname = dataset.filenames[i] if hasattr(dataset, 'filenames') and dataset.filenames else f'{i:06d}'
                    np.save(os.path.join(output_dir, f'{fname}_sr.npy'), result['sr'])
                    saved_files.append(f'{fname}_sr.npy')

                    self.main_log(f"Predicted {i+1}/{n_samples}: {fname}")

                    # 进度事件
                    self._log_json_event("predict_progress",
                        current=i+1, total=n_samples, filename=fname)

            # 保存测试样本用于可视化（复用已有逻辑）
            # NOTE: _save_test_samples() 会对前 N 个样本独立执行推理，
            # 与上面 predict 循环存在重复推理。这是已知的效率问题。
            # 后续优化方向：将 predict 循环已得到的 SR 结果缓存后传给
            # _save_test_samples()，避免二次推理。当前改动需改变
            # _save_test_samples() 接口，暂保留现状。
            self._save_test_samples(num_samples=min(4, n_samples))

            self._log_json_event("predict_end",
                n_samples=n_samples, output_dir=output_dir,
                saved_files=saved_files)
            self.main_log(f"Predictions saved to {output_dir}")

        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            error_type = type(e).__name__
            self.main_log(f"[FATAL] Predict crashed: {error_type}: {e}")
            self.main_log(tb)
            self._log_json_event(
                "training_error",
                error_type=error_type,
                error_message=str(e),
                traceback=tb,
                phase="predict",
            )
            raise
