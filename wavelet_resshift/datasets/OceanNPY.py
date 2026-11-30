"""
OceanNPY Dataset - 适配 ocean-preprocess 预处理输出的数据集类（带陆地掩码支持）

从 ocean-preprocess 工具生成的目录结构加载数据：
    dataset_root/
    ├── train/hr/{var}/*.npy    (每个 npy 文件: [H, W])
    ├── train/lr/{var}/*.npy    (每个 npy 文件: [h, w])
    ├── valid/hr/{var}/*.npy
    ├── valid/lr/{var}/*.npy
    ├── test/hr/{var}/*.npy
    ├── test/lr/{var}/*.npy
    └── static_variables/       (经纬度等静态变量)

多个变量按 channels 维度堆叠: [N, H, W, C]

@description OceanNPY Dataset - 适配 ocean-preprocess 预处理输出的数据集类（带陆地掩码支持）
@author Leizheng
@contributors kongzhiquan
@date 2026-02-06
@version 7.2.0

@changelog
  - 2026-02-10 Leizheng: v7.2.0 移除运行时 auto-patch，改为纯读取配置值
    - patch_size 由 generate_config.py 预计算，OceanNPY 不再独立计算
    - 消除配置/运行时 patch_size 不一致问题
  - 2026-02-09 kongzhiquan: v7.1.0 get_meta() 返回完整元数据
    - filenames/dyn_vars 传入 OceanNPYDatasetBase
    - get_coords() 重命名为 get_meta()，返回 dict 含经纬度、filename、dyn_vars
    - get_meta() 正确计算 sample_idx 索引 filename
  - 2026-02-09 kongzhiquan: v7.0.0 新增经纬度/日期/变量名元数据支持
    - _load_static_coords() 从 static_variables/ 加载经纬度
    - _load_split() 额外返回文件名列表
    - OceanNPYDataset 存储 lon/lat/dyn_vars/test_filenames 元数据
  - 2026-02-08 Leizheng: v6.1.0 修复 valid/test 网格切片索引越界
  - 2026-02-08 Leizheng: v6.0.0 patch 训练默认开启
    - 用户未指定 patch_size 时自动计算合理默认值（OOM 防护）
    - patch_size 需同时满足 scale 和 model_divisor 的整除要求
    - 数据过小时自动退化为全图训练
  - 2026-02-08 Leizheng: v5.0.0 验证/测试集也使用 patch 切片
    - valid/test 数据集传入 patch_size、scale、mask_hr
    - OceanNPYDatasetBase 非训练模式使用非重叠网格切片
    - __len__ 返回 样本数 × 每样本 patch 数
    - __getitem__ 按 (sample_idx, patch_idx) 解码
  - 2026-02-07 Leizheng: v4.0.0 读取 model_divisor，自动计算 patch_size
    - 当数据尺寸不能被 model_divisor 整除且未指定 patch_size 时自动计算
  - 2026-02-07 Leizheng: v3.0.0 添加 Patch 训练支持
    - OceanNPYDatasetBase 支持 patch_size 参数，训练时随机裁剪 HR/LR patch
    - 裁剪同时裁剪对应的 mask，返回 (x, y, mask_hr_patch) 三元组
    - 仅训练集裁剪，验证/测试集仍使用全图
  - 2026-02-06 Leizheng: v2.1.0 修复 PGN 归一化器 HR/LR 空间分辨率不匹配
    - PGN 模式下 HR 和 LR 使用各自独立的 normalizer（空间维度不同不能共用）
    - GN 模式下 HR 和 LR 共用同一个 normalizer（全局标量统计量）
    - normalizer 改为 dict: {'hr': normalizer_hr, 'lr': normalizer_lr}
  - 2026-02-06 Leizheng: v2.0.0 添加陆地掩码支持
    - _load_split() 中从 HR 数据第一个时间步生成 mask
    - NaN 填充为 0（在归一化之前）
    - 新增 mask_hr / mask_lr 属性供 trainer 使用
  - 原始版本: v1.0.0

从 ocean-preprocess 工具生成的目录结构加载数据：
    dataset_root/
    ├── train/hr/{var}/*.npy    (每个 npy 文件: [H, W])
    ├── train/lr/{var}/*.npy    (每个 npy 文件: [h, w])
    ├── valid/hr/{var}/*.npy
    ├── valid/lr/{var}/*.npy
    ├── test/hr/{var}/*.npy
    └── test/lr/{var}/*.npy

多个变量按 channels 维度堆叠: [N, H, W, C]
"""

import os
import glob
import math
import re
import numpy as np
import torch
from torch.utils.data import Dataset
from utils.normalizer import UnitGaussianNormalizer, GaussianNormalizer

# 经纬度文件名匹配模式（与 base.py 一致）
LON_PATTERNS = ['lon', 'longitude', 'lon_rho', 'lon_u', 'lon_v']
LAT_PATTERNS = ['lat', 'latitude', 'lat_rho', 'lat_u', 'lat_v']
DEFAULT_CONDITION_CHANNELS = [
    "x_norm",
    "y_norm",
    "z_norm",
    "t_norm",
    "source_dx_norm",
    "source_dy_norm",
    "source_r_norm",
]


def select_predict_shard(filenames, num_shards=1, shard_index=0, mode="sample"):
    """Select a deterministic, disjoint inference shard before loading arrays."""
    names = list(filenames)
    num_shards = int(num_shards)
    shard_index = int(shard_index)
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError("invalid predict shard count/index")
    if mode == "sample":
        groups = [[name] for name in names]
    elif mode == "event":
        grouped = {}
        for name in names:
            grouped.setdefault(str(name).rsplit("_", 1)[0], []).append(name)
        groups = list(grouped.values())
    else:
        raise ValueError("predict_shard_mode must be 'sample' or 'event'")
    selected_groups = np.array_split(np.asarray(groups, dtype=object), num_shards)[shard_index]
    selected = {name for group in selected_groups.tolist() for name in group}
    return [name for name in names if name in selected]


def _resolve_condition_channels(data_args):
    """Return the configured condition-channel list.

    Distinguishes "key absent" (fall back to defaults) from "explicitly empty"
    (honor the empty list). The old ``get(...) or DEFAULT`` idiom treated an
    explicit ``[]`` as falsy and silently restored the defaults, which broke
    the no-auxiliary-condition ablation.
    """
    value = data_args.get("condition_channels")
    return list(DEFAULT_CONDITION_CHANNELS if value is None else value)


class OceanNPYDataset:
    """
    从 ocean-preprocess 预处理输出目录加载数据（带陆地掩码支持）。

    Args:
        data_args (dict):
            - dataset_root (str): 预处理输出根目录
            - dyn_vars (list[str]): 动态变量列表，如 ["temp", "salt"]
            - normalize (bool): 是否归一化 (默认 True)
            - normalizer_type (str): 'PGN' 或 'GN' (默认 'PGN')
            - train_batchsize (int): 训练 batch size
            - eval_batchsize (int): 评估 batch size
    """

    def __init__(self, data_args, **kwargs):
        dataset_root = data_args['dataset_root'] if 'dataset_root' in data_args else data_args['data_path']
        dyn_vars = data_args['dyn_vars']
        hr_dyn_vars = data_args.get('hr_dyn_vars', dyn_vars)
        lr_dyn_vars = data_args.get('lr_dyn_vars', dyn_vars)
        normalize = data_args.get('normalize', True)
        normalizer_type = data_args.get('normalizer_type', 'PGN')
        pgn_align_lr_mean_to_hr = bool(
            data_args.get('pgn_align_lr_mean_to_hr', False)
        )
        pgn_lr_std_mode = str(data_args.get('pgn_lr_std_mode', 'hr_interp')).lower()
        if pgn_lr_std_mode not in {'hr_interp', 'own'}:
            raise ValueError(
                "pgn_lr_std_mode must be 'hr_interp' or 'own', "
                f"got {pgn_lr_std_mode!r}"
            )
        predict_only = bool(data_args.get('predict_only', False))
        normalizer_stats_path = data_args.get('normalizer_stats_path')
        cached_normalizer = bool(
            predict_only and normalize and normalizer_stats_path
            and os.path.isfile(normalizer_stats_path)
        )
        max_frame = data_args.get('max_frame', None)  # 新增：帧号上限过滤
        if predict_only and normalize and not cached_normalizer:
            print('[OceanNPY] predict_only disabled because normalize=true requires train statistics')
            predict_only = False

        # 训练/验证需要三个 split；推理且无需归一化统计时只加载 test，
        # 避免每个 baseline predict 都重复读取 10GB+ 的 train/valid npy。
        if predict_only:
            print('[OceanNPY] Predict-only loading: test split only')
            train_hr = train_lr = valid_hr = valid_lr = None
            train_filenames = valid_filenames = []
        else:
            train_hr, train_lr, train_filenames = self._load_split(
                dataset_root, 'train', hr_dyn_vars, lr_dyn_vars, max_frame)
            valid_hr, valid_lr, valid_filenames = self._load_split(
                dataset_root, 'valid', hr_dyn_vars, lr_dyn_vars, max_frame)
        predict_shard = None
        if predict_only:
            predict_shard = (
                int(data_args.get('predict_num_shards', 1)),
                int(data_args.get('predict_shard_index', 0)),
                str(data_args.get('predict_shard_mode', 'sample')),
            )
        test_hr, test_lr, test_filenames = self._load_split(
            dataset_root, 'test', hr_dyn_vars, lr_dyn_vars, max_frame,
            predict_shard=predict_shard)

        temporal_window = int(data_args.get('temporal_window', 1) or 1)
        temporal_stride = int(data_args.get('temporal_stride', 1) or 1)
        temporal_boundary = data_args.get('temporal_boundary', 'clamp')
        temporal_supervision_window = int(data_args.get('temporal_supervision_window', 1) or 1)
        temporal_supervision_stride = int(data_args.get('temporal_supervision_stride', 1) or 1)
        train_temporal_indices = valid_temporal_indices = test_temporal_indices = None
        if temporal_window > 1:
            if not predict_only:
                train_hr, train_lr, train_filenames, train_temporal_indices = self._build_temporal_split(
                    train_hr, train_lr, train_filenames, temporal_window, temporal_stride,
                    temporal_boundary, temporal_supervision_window, temporal_supervision_stride)
                valid_hr, valid_lr, valid_filenames, valid_temporal_indices = self._build_temporal_split(
                    valid_hr, valid_lr, valid_filenames, temporal_window, temporal_stride,
                    temporal_boundary, temporal_supervision_window, temporal_supervision_stride)
            test_hr, test_lr, test_filenames, test_temporal_indices = self._build_temporal_split(
                test_hr, test_lr, test_filenames, temporal_window, temporal_stride,
                temporal_boundary, temporal_supervision_window, temporal_supervision_stride)
            if predict_only:
                train_hr, train_lr, train_filenames, train_temporal_indices = (
                    test_hr, test_lr, test_filenames, test_temporal_indices)
                valid_hr, valid_lr, valid_filenames, valid_temporal_indices = (
                    test_hr, test_lr, test_filenames, test_temporal_indices)
            print(f'[OceanNPY] Temporal LR input: window={temporal_window}, '
                  f'stride={temporal_stride}, boundary={temporal_boundary}, '
                  f'LR channels={train_lr.shape[-1]}')
            if temporal_supervision_window > 1:
                print(f'[OceanNPY] Temporal supervision: window={temporal_supervision_window}, '
                      f'stride={temporal_supervision_stride}, boundary={temporal_boundary}')
        elif temporal_supervision_window > 1:
            raise ValueError("temporal_supervision_window requires temporal_window > 1")
        elif predict_only:
            train_hr, train_lr, train_filenames = test_hr, test_lr, test_filenames
            valid_hr, valid_lr, valid_filenames = test_hr, test_lr, test_filenames

        # 从 NaN 与 static_variables/*/*mask*.npy 合并生成有效区域 mask。
        # mask: True = 有效物理区域，False = 陆地/网格外/零波速等无效区域。
        mask_hr_spatial = (~torch.isnan(train_hr[0:1])).all(dim=-1, keepdim=True)
        mask_lr_spatial = (~torch.isnan(train_lr[0:1])).all(dim=-1, keepdim=True)
        static_mask_hr, static_mask_lr = self._load_static_masks(dataset_root)
        if static_mask_hr is not None:
            mask_hr_spatial = mask_hr_spatial & self._to_mask_tensor(
                static_mask_hr,
                mask_hr_spatial.shape,
                "HR static mask",
            )
        if static_mask_lr is not None:
            mask_lr_spatial = mask_lr_spatial & self._to_mask_tensor(
                static_mask_lr,
                mask_lr_spatial.shape,
                "LR static mask",
            )

        # 统计掩码信息
        hr_total = mask_hr_spatial.numel()
        hr_ocean = mask_hr_spatial.sum().item()
        hr_land = hr_total - hr_ocean
        lr_total = mask_lr_spatial.numel()
        lr_ocean = mask_lr_spatial.sum().item()
        lr_land = lr_total - lr_ocean

        print(f'[OceanNPY] HR mask: {hr_ocean}/{hr_total} ocean pixels ({hr_land} land, {hr_land/hr_total*100:.1f}%)')
        print(f'[OceanNPY] LR mask: {lr_ocean}/{lr_total} ocean pixels ({lr_land} land, {lr_land/lr_total*100:.1f}%)')
        if static_mask_hr is not None or static_mask_lr is not None:
            print('[OceanNPY] Static mask: loaded from static_variables/*/*mask*.npy')

        # NaN 填充为 0（必须在归一化之前）
        train_hr = torch.nan_to_num(train_hr, nan=0.0)
        train_lr = torch.nan_to_num(train_lr, nan=0.0)
        valid_hr = torch.nan_to_num(valid_hr, nan=0.0)
        valid_lr = torch.nan_to_num(valid_lr, nan=0.0)
        test_hr = torch.nan_to_num(test_hr, nan=0.0)
        test_lr = torch.nan_to_num(test_lr, nan=0.0)

        print(f'[OceanNPY] Train: HR {train_hr.shape}, LR {train_lr.shape}')
        print(f'[OceanNPY] Valid: HR {valid_hr.shape}, LR {valid_lr.shape}')
        print(f'[OceanNPY] Test:  HR {test_hr.shape}, LR {test_lr.shape}')

        # 归一化（在训练集上拟合，应用到所有 split）
        # 注意：PGN (UnitGaussianNormalizer) 是逐空间点归一化，mean/std 形状 = [N_spatial, C]
        #       HR 和 LR 空间分辨率不同（如 174240 vs 10890），所以 PGN 必须分别拟合
        #       GN (GaussianNormalizer) 是全局标量归一化，mean/std 是标量，可以共用
        if normalize and cached_normalizer:
            cache = np.load(normalizer_stats_path, allow_pickle=False)
            cached_type = str(cache['normalizer_type'].item())
            if cached_type != normalizer_type:
                raise ValueError(
                    f"normalizer cache type {cached_type!r} != {normalizer_type!r}"
                )
            factory = UnitGaussianNormalizer if normalizer_type == 'PGN' else GaussianNormalizer
            normalizer_hr = factory.from_stats(cache['hr_mean'], cache['hr_std'], float(cache['hr_eps']))
            normalizer_lr = factory.from_stats(cache['lr_mean'], cache['lr_std'], float(cache['lr_eps']))
            C_hr = test_hr.shape[-1]
            C_lr = test_lr.shape[-1]
            test_hr = normalizer_hr.encode(test_hr.reshape(test_hr.shape[0], -1, C_hr)).reshape(test_hr.shape)
            test_lr = normalizer_lr.encode(test_lr.reshape(test_lr.shape[0], -1, C_lr)).reshape(test_lr.shape)
            train_hr = valid_hr = test_hr
            train_lr = valid_lr = test_lr
            print(f'[OceanNPY] Loaded cached normalizer: {normalizer_stats_path}')
        elif normalize:
            B_hr, H, W, C_hr = train_hr.shape
            B_lr = train_lr.shape[0]
            h, w, C_lr = train_lr.shape[1], train_lr.shape[2], train_lr.shape[3]

            train_hr_flat = train_hr.reshape(B_hr, -1, C_hr)
            train_lr_flat = train_lr.reshape(B_lr, -1, C_lr)

            if normalizer_type == 'PGN':
                # HR/LR 来自独立数值求解器时，其振幅统计可以明显不同。
                # V3 用 own 保留 LR 自己的 mean/std；hr_interp 保持旧配置行为。
                normalizer_hr = UnitGaussianNormalizer(train_hr_flat)
                normalizer_lr = UnitGaussianNormalizer(train_lr_flat)

                if pgn_lr_std_mode == 'hr_interp':
                    if C_hr != C_lr:
                        raise ValueError(
                            "pgn_lr_std_mode='hr_interp' requires equal HR/LR physical "
                            f"channels, got HR={C_hr}, LR={C_lr}"
                        )
                    # 兼容旧 ResShift：把 HR std 插值到 LR 网格。
                    hr_std_2d = normalizer_hr.std.reshape(H, W, C_hr)
                    lr_std_interp = torch.nn.functional.interpolate(
                        hr_std_2d.permute(2, 0, 1).unsqueeze(0),
                        size=(h, w),
                        mode='bilinear',
                        align_corners=False
                    ).squeeze(0).permute(1, 2, 0).reshape(-1, C_lr)
                    normalizer_lr.std = lr_std_interp
                    print('[OceanNPY] PGN LR std mode: HR std interpolated to LR grid')
                else:
                    print('[OceanNPY] PGN LR std mode: independent LR statistics')
                if pgn_align_lr_mean_to_hr:
                    # ResShift 在归一化域直接把 LR 插值到 HR。若 LR/HR 使用
                    # 不同的逐点均值，条件场和目标场会落在不同坐标系中。
                    # 可选地把 HR 均值下采样到 LR 网格，使 patch 训练无需额外
                    # 携带裁剪坐标也能保持同一套 PGN 参考坐标。
                    hr_mean_2d = normalizer_hr.mean.reshape(H, W, C_hr)
                    lr_mean_interp = torch.nn.functional.interpolate(
                        hr_mean_2d.permute(2, 0, 1).unsqueeze(0),
                        size=(h, w),
                        mode='bilinear',
                        align_corners=False,
                    ).squeeze(0).permute(1, 2, 0).reshape(-1, C_lr)
                    normalizer_lr.mean = lr_mean_interp
                    print('[OceanNPY] PGN LR mean aligned from HR grid')
            else:
                # GN: 全局标量统计，HR 和 LR 共用同一个
                normalizer_hr = GaussianNormalizer(train_hr_flat)
                normalizer_lr = normalizer_hr

            stats_output = data_args.get('normalizer_stats_output_path')
            if stats_output:
                output_dir = os.path.dirname(os.path.abspath(stats_output))
                os.makedirs(output_dir, exist_ok=True)
                np.savez_compressed(
                    stats_output,
                    normalizer_type=np.asarray(normalizer_type),
                    hr_mean=normalizer_hr.mean.detach().cpu().numpy(),
                    hr_std=normalizer_hr.std.detach().cpu().numpy(),
                    hr_eps=np.asarray(normalizer_hr.eps),
                    lr_mean=normalizer_lr.mean.detach().cpu().numpy(),
                    lr_std=normalizer_lr.std.detach().cpu().numpy(),
                    lr_eps=np.asarray(normalizer_lr.eps),
                )
                print(f'[OceanNPY] Saved normalizer cache: {stats_output}')

            train_hr = normalizer_hr.encode(train_hr_flat).reshape(B_hr, H, W, C_hr)
            train_lr = normalizer_lr.encode(train_lr_flat).reshape(B_lr, h, w, C_lr)

            valid_hr = normalizer_hr.encode(valid_hr.reshape(valid_hr.shape[0], -1, C_hr)).reshape(valid_hr.shape)
            valid_lr = normalizer_lr.encode(valid_lr.reshape(valid_lr.shape[0], -1, C_lr)).reshape(valid_lr.shape)

            test_hr = normalizer_hr.encode(test_hr.reshape(test_hr.shape[0], -1, C_hr)).reshape(test_hr.shape)
            test_lr = normalizer_lr.encode(test_lr.reshape(test_lr.shape[0], -1, C_lr)).reshape(test_lr.shape)

            print(f'[OceanNPY] Normalizer type: {normalizer_type}')
            if normalizer_type == 'PGN':
                print(f'[OceanNPY] HR normalizer: mean/std shape {normalizer_hr.mean.shape}')
                print(f'[OceanNPY] LR normalizer: mean/std shape {normalizer_lr.mean.shape}')
        else:
            normalizer_hr = None
            normalizer_lr = None

        # normalizer 保存为 dict，方便 trainer 在 decode 时区分 HR/LR
        self.normalizer = {'hr': normalizer_hr, 'lr': normalizer_lr}
        # 保存 mask 供 trainer 使用
        self.mask_hr = mask_hr_spatial  # [1, H, W, 1] bool
        self.mask_lr = mask_lr_spatial  # [1, h, w, 1] bool

        # 加载经纬度元数据（直接从 static_variables/hr/ 和 lr/ 加载）
        lon_hr, lat_hr, lon_lr, lat_lr = self._load_static_coords(dataset_root)
        z_hr, z_lr = self._load_static_field_pair(dataset_root, field_names=("z",))

        self.condition_channel_names = []
        condition_contexts = {"train": None, "valid": None, "test": None}
        if data_args.get("append_condition_channels", False):
            self.condition_channel_names = _resolve_condition_channels(data_args)
            condition_base = self._build_condition_base_context(
                data_args=data_args,
                dataset_root=dataset_root,
                lr_shape=tuple(train_lr.shape[1:3]),
                lon_lr=lon_lr,
                lat_lr=lat_lr,
                z_lr=z_lr,
            )
            all_condition_filenames = train_filenames + valid_filenames + test_filenames
            frame_min, frame_max = self._frame_index_bounds(all_condition_filenames)
            condition_contexts = {
                "train": self._build_split_condition_context(
                    condition_base, train_filenames, frame_min, frame_max
                ),
                "valid": self._build_split_condition_context(
                    condition_base, valid_filenames, frame_min, frame_max
                ),
                "test": self._build_split_condition_context(
                    condition_base, test_filenames, frame_min, frame_max
                ),
            }
            print(
                "[OceanNPY] Condition channels appended at __getitem__: "
                f"{self.condition_channel_names} "
                f"(+{len(self.condition_channel_names)} LR channels)"
            )

        self.lon_hr = lon_hr          # np.ndarray 1D/2D or None
        self.lat_hr = lat_hr          # np.ndarray 1D/2D or None
        self.lon_lr = lon_lr          # np.ndarray 1D/2D or None
        self.lat_lr = lat_lr          # np.ndarray 1D/2D or None
        self.dyn_vars = hr_dyn_vars      # list[str]
        self.hr_dyn_vars = hr_dyn_vars   # list[str]
        self.lr_dyn_vars = lr_dyn_vars   # list[str]
        self.test_filenames = test_filenames  # list[str]

        # Patch 训练参数（由 generate_config.py 预计算，这里只读取）
        patch_size = data_args.get('patch_size', None)
        scale = data_args.get('sample_factor', 1)
        H, W = train_hr.shape[1], train_hr.shape[2]

        if patch_size is not None:
            assert patch_size <= H and patch_size <= W, (
                f"patch_size ({patch_size}) must be <= HR spatial dims ({H}x{W})")
            assert patch_size % scale == 0, (
                f"patch_size ({patch_size}) must be divisible by scale ({scale})")
            print(f'[OceanNPY] Patch training: HR patch {patch_size}x{patch_size}, '
                  f'LR patch {patch_size//scale}x{patch_size//scale}')
        else:
            print(f'[OceanNPY] Full-image training (data {H}x{W})')

        self.train_dataset = OceanNPYDatasetBase(
            train_lr, train_hr, mode='train',
            patch_size=patch_size, scale=scale, mask_hr=mask_hr_spatial,
            lon_hr=lon_hr, lat_hr=lat_hr, lon_lr=lon_lr, lat_lr=lat_lr,
            filenames=train_filenames, dyn_vars=hr_dyn_vars,
            temporal_supervision_indices=train_temporal_indices,
            condition_context=condition_contexts["train"])
        self.valid_dataset = OceanNPYDatasetBase(
            valid_lr, valid_hr, mode='valid',
            patch_size=patch_size, scale=scale, mask_hr=mask_hr_spatial,
            lon_hr=lon_hr, lat_hr=lat_hr, lon_lr=lon_lr, lat_lr=lat_lr,
            filenames=valid_filenames, dyn_vars=hr_dyn_vars,
            temporal_supervision_indices=valid_temporal_indices,
            condition_context=condition_contexts["valid"])
        self.test_dataset = OceanNPYDatasetBase(
            test_lr, test_hr, mode='test',
            patch_size=patch_size, scale=scale, mask_hr=mask_hr_spatial,
            lon_hr=lon_hr, lat_hr=lat_hr, lon_lr=lon_lr, lat_lr=lat_lr,
            filenames=test_filenames, dyn_vars=hr_dyn_vars,
            temporal_supervision_indices=test_temporal_indices,
            condition_context=condition_contexts["test"])

    def _load_var_stack(self, dataset_root, split, resolution, dyn_vars, max_frame=None,
                        predict_shard=None):
        """加载并按变量通道堆叠，支持按帧号过滤。"""
        arrays = []
        filenames = None

        def extract_frame_number(filename):
            """从文件名提取帧号，格式如 S1.COVZ_000083"""
            match = re.search(r'_(\d+)$', filename)
            return int(match.group(1)) if match else None

        for var in dyn_vars:
            var_dir = os.path.join(dataset_root, split, resolution, var)

            if not os.path.isdir(var_dir):
                raise FileNotFoundError(
                    f"{resolution.upper()} directory not found: {var_dir}"
                )

            files = sorted(glob.glob(os.path.join(var_dir, '*.npy')))
            if len(files) == 0:
                raise FileNotFoundError(f"No .npy files found in {var_dir}")

            # 过滤帧号
            if max_frame is not None:
                filtered_files = []
                for f in files:
                    basename = os.path.splitext(os.path.basename(f))[0]
                    frame_num = extract_frame_number(basename)
                    if frame_num is None or frame_num < max_frame:
                        filtered_files.append(f)
                files = filtered_files
                if len(files) == 0:
                    raise ValueError(f"No files remain after max_frame={max_frame} filter in {var_dir}")

            current_filenames = [
                os.path.splitext(os.path.basename(f))[0]
                for f in files
            ]
            if predict_shard is not None:
                count, index, mode = predict_shard
                selected_names = set(select_predict_shard(current_filenames, count, index, mode))
                files = [f for f, name in zip(files, current_filenames) if name in selected_names]
                current_filenames = [name for name in current_filenames if name in selected_names]
            if filenames is None:
                filenames = current_filenames
            elif filenames != current_filenames:
                raise ValueError(
                    f"Filename mismatch across {resolution.upper()} variables in {split}: "
                    f"{var}"
                )

            arrays.append(np.stack([np.load(f) for f in files], axis=0))

        data = np.stack(arrays, axis=-1)
        return data, filenames or []

    def _load_split(self, dataset_root, split, hr_dyn_vars, lr_dyn_vars, max_frame=None,
                    predict_shard=None):
        """
        加载某个 split 的 HR 和 LR 数据。

        Args:
            max_frame: 如果指定，只加载帧号 < max_frame 的文件（从文件名提取帧号）

        Returns:
            hr_data: [N, H, W, C] tensor
            lr_data: [N, h, w, C] tensor
            filenames: list[str] 排序后的文件名（不含 .npy 扩展名）
        """
        hr_data, hr_filenames = self._load_var_stack(
            dataset_root, split, 'hr', hr_dyn_vars, max_frame, predict_shard)
        lr_data, lr_filenames = self._load_var_stack(
            dataset_root, split, 'lr', lr_dyn_vars, max_frame, predict_shard)

        if hr_filenames != lr_filenames:
            raise ValueError(
                f"HR/LR filename mismatch in {split}: "
                f"HR={len(hr_filenames)}, LR={len(lr_filenames)}"
            )

        return (torch.tensor(hr_data, dtype=torch.float32),
                torch.tensor(lr_data, dtype=torch.float32),
                hr_filenames)

    @staticmethod
    def _split_temporal_filename(filename):
        """Return (case_key, frame_index) parsed from names like S1_TTTZ_000001."""
        match = re.match(r'^(?P<case>.+?)[_-](?P<frame>\d+)$', filename)
        if match is None:
            raise ValueError(
                f"Cannot parse temporal frame id from filename {filename!r}; "
                "expected a trailing numeric frame id such as S1_TTTZ_000001."
            )
        return match.group('case'), int(match.group('frame'))

    @staticmethod
    def _source_name_from_case(case_name):
        if case_name.startswith("S1_") or case_name.startswith("S1."):
            return case_name[3:]
        return case_name

    @staticmethod
    def _frame_index_bounds(filenames):
        frames = [
            OceanNPYDataset._split_temporal_filename(filename)[1]
            for filename in filenames
        ]
        if not frames:
            return 0, 0
        return min(frames), max(frames)

    @staticmethod
    def _load_source_locations(info_path):
        if not info_path or not os.path.exists(info_path):
            return {}

        locations = {}
        in_location_section = False
        with open(info_path, "r", encoding="utf-8", errors="ignore") as file_obj:
            for raw_line in file_obj:
                line = raw_line.strip()
                if not line:
                    continue
                if "震源位置信息" in line:
                    in_location_section = True
                    continue
                if not in_location_section:
                    continue
                parts = line.split()
                if len(parts) < 3:
                    continue
                try:
                    locations[parts[0]] = (float(parts[1]), float(parts[2]))
                except ValueError:
                    continue
        return locations

    @staticmethod
    def _project_lonlat_to_avs_xy_m(longitude, latitude, utm_zone=60):
        semi_major_axis = 6378137.0
        flattening = 1.0 / 298.257223563
        scale_factor = 0.9996
        eccentricity = math.sqrt(flattening * (2.0 - flattening))
        eccentricity_sq = eccentricity * eccentricity
        second_eccentricity_sq = eccentricity_sq / (1.0 - eccentricity_sq)

        lat_rad = math.radians(latitude)
        lon_rad = math.radians(longitude)
        central_lon_rad = math.radians((utm_zone - 1) * 6 - 180 + 3)

        sin_lat = math.sin(lat_rad)
        cos_lat = math.cos(lat_rad)
        tan_lat = math.tan(lat_rad)
        n_value = semi_major_axis / math.sqrt(1.0 - eccentricity_sq * sin_lat * sin_lat)
        t_value = tan_lat * tan_lat
        c_value = second_eccentricity_sq * cos_lat * cos_lat
        a_value = cos_lat * (lon_rad - central_lon_rad)

        meridional_arc = semi_major_axis * (
            (1.0 - eccentricity_sq / 4.0 - 3.0 * eccentricity_sq**2 / 64.0 - 5.0 * eccentricity_sq**3 / 256.0)
            * lat_rad
            - (3.0 * eccentricity_sq / 8.0 + 3.0 * eccentricity_sq**2 / 32.0 + 45.0 * eccentricity_sq**3 / 1024.0)
            * math.sin(2.0 * lat_rad)
            + (15.0 * eccentricity_sq**2 / 256.0 + 45.0 * eccentricity_sq**3 / 1024.0)
            * math.sin(4.0 * lat_rad)
            - (35.0 * eccentricity_sq**3 / 3072.0) * math.sin(6.0 * lat_rad)
        )

        easting = (
            scale_factor
            * n_value
            * (
                a_value
                + (1.0 - t_value + c_value) * a_value**3 / 6.0
                + (
                    5.0
                    - 18.0 * t_value
                    + t_value * t_value
                    + 72.0 * c_value
                    - 58.0 * second_eccentricity_sq
                )
                * a_value**5
                / 120.0
            )
            + 500000.0
        )
        northing = scale_factor * (
            meridional_arc
            + n_value
            * tan_lat
            * (
                a_value * a_value / 2.0
                + (5.0 - t_value + 9.0 * c_value + 4.0 * c_value * c_value)
                * a_value**4
                / 24.0
                + (
                    61.0
                    - 58.0 * t_value
                    + t_value * t_value
                    + 600.0 * c_value
                    - 330.0 * second_eccentricity_sq
                )
                * a_value**6
                / 720.0
            )
        )
        if latitude < 0:
            northing += 10000000.0
        avs_y = northing - 10000000.0 if latitude < 0 else northing
        return float(easting), float(avs_y)

    @staticmethod
    def _coerce_static_grid(array, shape, axis):
        height, width = shape
        if array is None:
            if axis == "x":
                return np.tile(np.arange(width, dtype=np.float32), (height, 1))
            if axis == "y":
                return np.tile(np.arange(height, dtype=np.float32)[:, None], (1, width))
            return np.zeros(shape, dtype=np.float32)

        grid = np.asarray(array, dtype=np.float32)
        if grid.ndim == 1:
            if axis == "x" and grid.shape[0] == width:
                grid = np.tile(grid[None, :], (height, 1))
            elif axis == "y" and grid.shape[0] == height:
                grid = np.tile(grid[:, None], (1, width))
            else:
                raise ValueError(
                    f"Cannot broadcast static {axis}-grid shape {grid.shape} to {shape}"
                )
        if tuple(grid.shape) != tuple(shape):
            raise ValueError(f"Static {axis}-grid shape mismatch: {grid.shape} != {shape}")
        return grid.astype(np.float32, copy=False)

    @staticmethod
    def _normalize_minus_one_one(array):
        arr = np.asarray(array, dtype=np.float32)
        finite = np.isfinite(arr)
        if not finite.any():
            return np.zeros_like(arr, dtype=np.float32)
        min_value = float(np.nanmin(arr[finite]))
        max_value = float(np.nanmax(arr[finite]))
        if max_value - min_value <= 1e-12:
            return np.zeros_like(arr, dtype=np.float32)
        norm = 2.0 * (arr - min_value) / (max_value - min_value) - 1.0
        return np.nan_to_num(norm, nan=0.0).astype(np.float32, copy=False)

    @staticmethod
    def _build_condition_base_context(
        *,
        data_args,
        dataset_root,
        lr_shape,
        lon_lr,
        lat_lr,
        z_lr,
    ):
        x_grid = OceanNPYDataset._coerce_static_grid(lon_lr, lr_shape, "x")
        y_grid = OceanNPYDataset._coerce_static_grid(lat_lr, lr_shape, "y")
        z_grid = OceanNPYDataset._coerce_static_grid(z_lr, lr_shape, "z")
        x_range = float(np.nanmax(x_grid) - np.nanmin(x_grid))
        y_range = float(np.nanmax(y_grid) - np.nanmin(y_grid))
        domain_diag = math.sqrt(x_range * x_range + y_range * y_range)
        if domain_diag <= 1e-12:
            domain_diag = 1.0

        condition_channel_names = _resolve_condition_channels(data_args)
        source_info_path = data_args.get("source_info_path")
        requires_source_metadata = any(
            name.startswith("source_") for name in condition_channel_names
        )
        if requires_source_metadata and not source_info_path:
            raise ValueError(
                "source_info_path is required when source-offset condition "
                "channels are enabled"
            )
        if requires_source_metadata and not os.path.isfile(source_info_path):
            raise FileNotFoundError(
                f"source_info_path does not exist: {source_info_path}"
            )
        source_mode = str(data_args.get("source_coordinate_mode", "lonlat")).lower()
        source_utm_zone = int(data_args.get("source_utm_zone", 60))
        raw_locations = OceanNPYDataset._load_source_locations(source_info_path)
        source_locations = {}
        for name, (first, second) in raw_locations.items():
            if source_mode == "lonlat":
                source_locations[name] = OceanNPYDataset._project_lonlat_to_avs_xy_m(
                    longitude=first,
                    latitude=second,
                    utm_zone=source_utm_zone,
                )
            elif source_mode in {"avs_m", "xy_m"}:
                source_locations[name] = (float(first), float(second))
            else:
                raise ValueError(
                    "source_coordinate_mode must be 'lonlat' or 'avs_m', "
                    f"got {source_mode!r}"
                )

        return {
            "channel_names": condition_channel_names,
            "x_raw": torch.as_tensor(x_grid, dtype=torch.float32),
            "y_raw": torch.as_tensor(y_grid, dtype=torch.float32),
            "x_norm": torch.as_tensor(
                OceanNPYDataset._normalize_minus_one_one(x_grid), dtype=torch.float32
            ),
            "y_norm": torch.as_tensor(
                OceanNPYDataset._normalize_minus_one_one(y_grid), dtype=torch.float32
            ),
            "z_norm": torch.as_tensor(
                OceanNPYDataset._normalize_minus_one_one(z_grid), dtype=torch.float32
            ),
            "domain_diag": float(domain_diag),
            "source_locations": source_locations,
        }

    @staticmethod
    def _build_split_condition_context(base_context, filenames, frame_min, frame_max):
        denom = float(max(frame_max - frame_min, 1))
        frame_norms = []
        source_xy = []
        for filename in filenames:
            case_name, frame_index = OceanNPYDataset._split_temporal_filename(filename)
            frame_norms.append((float(frame_index) - float(frame_min)) / denom)
            source_name = OceanNPYDataset._source_name_from_case(case_name)
            source_xy.append(base_context["source_locations"].get(source_name))

        context = dict(base_context)
        context["frame_norms"] = torch.as_tensor(frame_norms, dtype=torch.float32)
        context["source_xy"] = source_xy
        return context

    @staticmethod
    def _build_temporal_split(
        hr_data,
        lr_data,
        filenames,
        temporal_window,
        temporal_stride,
        boundary,
        supervision_window=1,
        supervision_stride=1,
    ):
        """Concatenate neighboring LR frames along channels and keep center HR targets."""
        if temporal_window % 2 == 0:
            raise ValueError(f"temporal_window must be odd, got {temporal_window}")
        if temporal_window < 1:
            raise ValueError(f"temporal_window must be >= 1, got {temporal_window}")
        if temporal_stride < 1:
            raise ValueError(f"temporal_stride must be >= 1, got {temporal_stride}")
        if supervision_window % 2 == 0:
            raise ValueError(f"temporal_supervision_window must be odd, got {supervision_window}")
        if supervision_window < 1:
            raise ValueError(f"temporal_supervision_window must be >= 1, got {supervision_window}")
        if supervision_stride < 1:
            raise ValueError(f"temporal_supervision_stride must be >= 1, got {supervision_stride}")
        if boundary != 'clamp':
            raise ValueError(f"Only temporal_boundary='clamp' is supported, got {boundary!r}")

        groups = {}
        for index, filename in enumerate(filenames):
            case_key, frame_index = OceanNPYDataset._split_temporal_filename(filename)
            groups.setdefault(case_key, []).append((frame_index, index))

        radius = temporal_window // 2
        temporal_lr = []
        center_hr = []
        center_filenames = []
        supervision_indices = [] if supervision_window > 1 else None
        supervision_radius = supervision_window // 2

        for items in groups.values():
            items = sorted(items, key=lambda item: item[0])
            indices = [index for _, index in items]
            last_position = len(indices) - 1
            local_output_indices = []

            for position, center_index in enumerate(indices):
                frame_indices = []
                for offset in range(-radius, radius + 1):
                    neighbor_position = position + offset * temporal_stride
                    neighbor_position = max(0, min(last_position, neighbor_position))
                    frame_indices.append(indices[neighbor_position])

                local_output_indices.append(len(temporal_lr))
                temporal_lr.append(torch.cat([lr_data[i] for i in frame_indices], dim=-1))
                center_hr.append(hr_data[center_index])
                center_filenames.append(filenames[center_index])

            if supervision_indices is not None:
                for position in range(len(local_output_indices)):
                    sample_indices = []
                    for offset in range(-supervision_radius, supervision_radius + 1):
                        neighbor_position = position + offset * supervision_stride
                        neighbor_position = max(0, min(last_position, neighbor_position))
                        sample_indices.append(local_output_indices[neighbor_position])
                    supervision_indices.append(sample_indices)

        if supervision_indices is not None:
            supervision_indices = torch.tensor(supervision_indices, dtype=torch.long)

        return (
            torch.stack(center_hr, dim=0),
            torch.stack(temporal_lr, dim=0),
            center_filenames,
            supervision_indices,
        )

    @staticmethod
    def _find_lon_lat(npy_files):
        """从 npy 文件列表中匹配经纬度文件并加载。"""
        lon = None
        lat = None
        for fpath in npy_files:
            basename = os.path.splitext(os.path.basename(fpath))[0]
            # 文件名格式: xx_varname（xx 为两位数字前缀）
            parts = basename.split('_', 1)
            varname = parts[1] if len(parts) > 1 else parts[0]
            varname_lower = varname.lower()

            if lon is None and varname_lower in LON_PATTERNS:
                lon = np.load(fpath)
            elif lat is None and varname_lower in LAT_PATTERNS:
                lat = np.load(fpath)

            if lon is not None and lat is not None:
                break
        return lon, lat

    @staticmethod
    def _load_static_coords(dataset_root):
        """
        从 dataset_root/static_variables/hr/ 和 lr/ 子目录加载经纬度。

        目录结构：
          static_variables/
          ├── hr/  (00_lon_rho.npy, 10_lat_rho.npy, ...)
          └── lr/  (00_lon_rho.npy, 10_lat_rho.npy, ...)

        Returns:
            (lon_hr, lat_hr, lon_lr, lat_lr): 各为 np.ndarray (1D 或 2D) 或 None
        """
        static_dir = os.path.join(dataset_root, 'static_variables')
        if not os.path.isdir(static_dir):
            return None, None, None, None

        hr_dir = os.path.join(static_dir, 'hr')
        lr_dir = os.path.join(static_dir, 'lr')

        if os.path.isdir(hr_dir):
            hr_files = sorted(glob.glob(os.path.join(hr_dir, '*.npy')))
            lon_hr, lat_hr = OceanNPYDataset._find_lon_lat(hr_files)
        else:
            lon_hr, lat_hr = None, None

        if os.path.isdir(lr_dir):
            lr_files = sorted(glob.glob(os.path.join(lr_dir, '*.npy')))
            lon_lr, lat_lr = OceanNPYDataset._find_lon_lat(lr_files)
        else:
            lon_lr, lat_lr = None, None

        return lon_hr, lat_hr, lon_lr, lat_lr

    @staticmethod
    def _find_static_field(npy_files, field_names):
        normalized_names = {name.lower() for name in field_names}
        for fpath in npy_files:
            basename = os.path.splitext(os.path.basename(fpath))[0]
            parts = basename.split('_', 1)
            varname = parts[1] if len(parts) > 1 else parts[0]
            varname_lower = varname.lower()
            if varname_lower in normalized_names:
                return np.load(fpath)
        return None

    @staticmethod
    def _load_static_field_pair(dataset_root, field_names):
        static_dir = os.path.join(dataset_root, 'static_variables')
        if not os.path.isdir(static_dir):
            return None, None

        values = []
        for resolution in ("hr", "lr"):
            resolution_dir = os.path.join(static_dir, resolution)
            if os.path.isdir(resolution_dir):
                values.append(
                    OceanNPYDataset._find_static_field(
                        sorted(glob.glob(os.path.join(resolution_dir, '*.npy'))),
                        field_names,
                    )
                )
            else:
                values.append(None)
        return values[0], values[1]

    @staticmethod
    def _find_static_mask(npy_files):
        for fpath in npy_files:
            basename = os.path.splitext(os.path.basename(fpath))[0].lower()
            if 'mask' in basename:
                return np.load(fpath)
        return None

    @staticmethod
    def _load_static_masks(dataset_root):
        static_dir = os.path.join(dataset_root, 'static_variables')
        if not os.path.isdir(static_dir):
            return None, None

        hr_dir = os.path.join(static_dir, 'hr')
        lr_dir = os.path.join(static_dir, 'lr')

        hr_mask = None
        lr_mask = None
        if os.path.isdir(hr_dir):
            hr_mask = OceanNPYDataset._find_static_mask(
                sorted(glob.glob(os.path.join(hr_dir, '*.npy')))
            )
        if os.path.isdir(lr_dir):
            lr_mask = OceanNPYDataset._find_static_mask(
                sorted(glob.glob(os.path.join(lr_dir, '*.npy')))
            )
        return hr_mask, lr_mask

    @staticmethod
    def _to_mask_tensor(mask_array, expected_shape, label):
        mask = torch.as_tensor(mask_array, dtype=torch.float32)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0).unsqueeze(-1)
        elif mask.ndim == 3:
            if mask.shape[0] == 1:
                mask = mask.unsqueeze(-1)
            elif mask.shape[-1] == 1:
                mask = mask.unsqueeze(0)
        if tuple(mask.shape) != tuple(expected_shape):
            raise ValueError(
                f"{label} shape mismatch: {tuple(mask.shape)} != {tuple(expected_shape)}"
            )
        return torch.isfinite(mask) & (mask > 0)


class OceanNPYDatasetBase(Dataset):
    """
    PyTorch Dataset wrapper，支持可选的 Patch 裁剪。

    - train 模式: 随机裁剪 patch（数据增强）
    - valid/test 模式: 非重叠网格切片（确定性，覆盖大部分面积）
    - 无 patch_size: 返回全图

    Args:
        x (Tensor): LR input [N, h, w, C]
        y (Tensor): HR target [N, H, W, C]
        mode (str): 'train', 'valid', or 'test'
        patch_size (int|None): HR patch 尺寸，None 则不裁剪
        scale (int): 超分辨率倍数（用于推导 LR patch 坐标）
        mask_hr (Tensor|None): [1, H, W, 1] bool，HR 掩码
        lon_hr (np.ndarray|None): HR 经度，1D [W] 或 2D [H, W]
        lat_hr (np.ndarray|None): HR 纬度，1D [H] 或 2D [H, W]
        lon_lr (np.ndarray|None): LR 经度，1D [w] 或 2D [h, w]
        lat_lr (np.ndarray|None): LR 纬度，1D [h] 或 2D [h, w]
        filenames (list[str]|None): 样本文件名列表（不含扩展名）
        dyn_vars (list[str]|None): 动态变量名列表

    Returns:
        有 patch_size 且有 mask_hr 时: (x, y, mask_hr_patch)
        其他情况: (x, y)
    """

    def __init__(self, x, y, mode='train', patch_size=None, scale=1, mask_hr=None,
                 lon_hr=None, lat_hr=None, lon_lr=None, lat_lr=None,
                 filenames=None, dyn_vars=None, temporal_supervision_indices=None,
                 condition_context=None, **kwargs):
        self.mode = mode
        self.x = x
        self.y = y
        self.patch_size = patch_size
        self.scale = scale
        self.mask_hr = mask_hr  # [1, H, W, 1] bool or None
        self.lon_hr = lon_hr    # np.ndarray 1D/2D or None
        self.lat_hr = lat_hr    # np.ndarray 1D/2D or None
        self.lon_lr = lon_lr    # np.ndarray 1D/2D or None
        self.lat_lr = lat_lr    # np.ndarray 1D/2D or None
        self.filenames = filenames  # list[str] or None
        self.dyn_vars = dyn_vars    # list[str] or None
        self.temporal_supervision_indices = temporal_supervision_indices
        self.condition_context = condition_context
        self.mode = mode
        # 非训练模式 + 有 patch_size：预计算非重叠网格位置
        if patch_size is not None and mode != 'train':
            H, W = y.shape[1], y.shape[2]
            self._grid_positions = [
                (top, left)
                for top in range(0, H - patch_size + 1, patch_size)
                for left in range(0, W - patch_size + 1, patch_size)
            ]
            if len(self._grid_positions) == 0:
                # patch_size > 数据尺寸，退化为全图（不裁剪）
                self._grid_positions = None
            else:
                covered_h = (H // patch_size) * patch_size
                covered_w = (W // patch_size) * patch_size
                if covered_h < H or covered_w < W:
                    print(f'[OceanNPY] {mode} 网格切片: {len(self._grid_positions)} patches '
                          f'({covered_h}x{covered_w} / {H}x{W}, '
                          f'覆盖率 {covered_h*covered_w/(H*W)*100:.1f}%)')
        else:
            self._grid_positions = None

    def __len__(self):
        if self._grid_positions is not None:
            return len(self.x) * len(self._grid_positions)
        return len(self.x)

    def _append_condition_channels(self, x, sample_idx, top=0, left=0):
        if self.condition_context is None:
            return x

        height, width = x.shape[0], x.shape[1]
        channels = []
        context = self.condition_context
        x_raw = context["x_raw"][top:top + height, left:left + width]
        y_raw = context["y_raw"][top:top + height, left:left + width]

        for name in context["channel_names"]:
            if name in {"x_norm", "y_norm", "z_norm"}:
                channel = context[name][top:top + height, left:left + width]
            elif name == "t_norm":
                value = context["frame_norms"][int(sample_idx)]
                channel = torch.full((height, width), value, dtype=torch.float32)
            elif name in {"source_dx_norm", "source_dy_norm", "source_r_norm"}:
                source_xy = context["source_xy"][int(sample_idx)]
                if source_xy is None:
                    channel = torch.zeros((height, width), dtype=torch.float32)
                else:
                    source_x, source_y = source_xy
                    dx = (x_raw - float(source_x)) / context["domain_diag"]
                    dy = (y_raw - float(source_y)) / context["domain_diag"]
                    if name == "source_dx_norm":
                        channel = dx
                    elif name == "source_dy_norm":
                        channel = dy
                    else:
                        channel = torch.sqrt(dx * dx + dy * dy)
            else:
                raise ValueError(f"Unsupported condition channel: {name}")
            channels.append(channel.to(dtype=x.dtype).unsqueeze(-1))

        if not channels:
            return x
        condition = torch.cat(channels, dim=-1).to(device=x.device)
        return torch.cat([x, condition], dim=-1)

    def __getitem__(self, idx):
        if self._grid_positions is not None:
            # 非训练模式的网格切片
            n_patches = len(self._grid_positions)
            sample_idx = idx // n_patches
            patch_idx = idx % n_patches
            top, left = self._grid_positions[patch_idx]

            x = self.x[sample_idx]
            y = self.y[sample_idx]
            x_seq = y_seq = None
            if self.temporal_supervision_indices is not None:
                seq_indices = self.temporal_supervision_indices[sample_idx]
                x_seq = self.x[seq_indices]
                y_seq = self.y[seq_indices]
            ps = self.patch_size

            y = y[top:top+ps, left:left+ps, :]
            if y_seq is not None:
                y_seq = y_seq[:, top:top+ps, left:left+ps, :]

            lr_ps = ps // self.scale
            lr_top = top // self.scale
            lr_left = left // self.scale
            x = x[lr_top:lr_top+lr_ps, lr_left:lr_left+lr_ps, :]
            if x_seq is not None:
                x_seq = x_seq[:, lr_top:lr_top+lr_ps, lr_left:lr_left+lr_ps, :]
            x = self._append_condition_channels(x, sample_idx, lr_top, lr_left)
            if x_seq is not None:
                x_seq = torch.stack(
                    [
                        self._append_condition_channels(x_seq_item, int(seq_index), lr_top, lr_left)
                        for x_seq_item, seq_index in zip(x_seq, seq_indices)
                    ],
                    dim=0,
                )

            if self.mask_hr is not None:
                mask_hr_patch = self.mask_hr[0, top:top+ps, left:left+ps, :]
                if x_seq is not None:
                    return x, y, mask_hr_patch, x_seq, y_seq
                return x, y, mask_hr_patch

            if x_seq is not None:
                return x, y, x_seq, y_seq
            return x, y

        x = self.x[idx]  # [h, w, C]
        y = self.y[idx]  # [H, W, C]
        x_seq = y_seq = None
        if self.temporal_supervision_indices is not None:
            seq_indices = self.temporal_supervision_indices[idx]
            x_seq = self.x[seq_indices]
            y_seq = self.y[seq_indices]

        if self.patch_size is not None and self.mode == 'train':
            H, W, C = y.shape
            ps = self.patch_size

            # 随机裁剪 HR patch（起点对齐 scale，确保 LR/HR 对齐）
            if self.scale and self.scale > 1:
                max_top = H - ps
                max_left = W - ps
                top_steps = max_top // self.scale
                left_steps = max_left // self.scale
                top = int(torch.randint(0, top_steps + 1, (1,)).item()) * self.scale
                left = int(torch.randint(0, left_steps + 1, (1,)).item()) * self.scale
            else:
                top = torch.randint(0, H - ps + 1, (1,)).item()
                left = torch.randint(0, W - ps + 1, (1,)).item()
            y = y[top:top+ps, left:left+ps, :]
            if y_seq is not None:
                y_seq = y_seq[:, top:top+ps, left:left+ps, :]

            # 推导对应的 LR patch 坐标
            lr_ps = ps // self.scale
            lr_top = top // self.scale
            lr_left = left // self.scale
            x = x[lr_top:lr_top+lr_ps, lr_left:lr_left+lr_ps, :]
            if x_seq is not None:
                x_seq = x_seq[:, lr_top:lr_top+lr_ps, lr_left:lr_left+lr_ps, :]
            x = self._append_condition_channels(x, idx, lr_top, lr_left)
            if x_seq is not None:
                x_seq = torch.stack(
                    [
                        self._append_condition_channels(x_seq_item, int(seq_index), lr_top, lr_left)
                        for x_seq_item, seq_index in zip(x_seq, seq_indices)
                    ],
                    dim=0,
                )

            # 裁剪对应的 mask patch
            if self.mask_hr is not None:
                mask_hr_patch = self.mask_hr[0, top:top+ps, left:left+ps, :]  # [ps, ps, 1]
                if x_seq is not None:
                    return x, y, mask_hr_patch, x_seq, y_seq
                return x, y, mask_hr_patch

        x = self._append_condition_channels(x, idx, 0, 0)
        if x_seq is not None:
            x_seq = torch.stack(
                [
                    self._append_condition_channels(x_seq_item, int(seq_index), 0, 0)
                    for x_seq_item, seq_index in zip(x_seq, seq_indices)
                ],
                dim=0,
            )
            return x, y, x_seq, y_seq
        return x, y

    def get_meta(self, idx):
        """
        返回第 idx 个样本对应的元数据（经纬度、文件名、变量名）。
        注意：
        - 当 mode='train' 且 patch_size 不为 None 时，patch会是随机裁剪的，因此经纬度等元数据不适用
        - 以及，分布式训练时同一 idx 可能对应不同 patch，元数据也不适用。因此在训练模式下不支持 get_meta()。

        Returns:
            dict:
                lon_hr, lat_hr, lon_lr, lat_lr — numpy 数组或 None（含 patch 裁剪）
                filename — str or None（该样本对应的文件名）
                dyn_vars — list[str] or None（变量名列表）
        """
        if self.mode == 'train':
            raise NotImplementedError("get_meta() not supported in 'train' mode")

        lon_hr = self.lon_hr
        lat_hr = self.lat_hr
        lon_lr = self.lon_lr
        lat_lr = self.lat_lr

        if self._grid_positions is not None:
            n_patches = len(self._grid_positions)
            sample_idx = idx // n_patches
            patch_idx = idx % n_patches
            top, left = self._grid_positions[patch_idx]
            ps = self.patch_size

            lr_ps = ps // self.scale
            lr_top = top // self.scale
            lr_left = left // self.scale

            if lon_hr is not None:
                lon_hr = lon_hr[left:left+ps] if lon_hr.ndim == 1 else lon_hr[top:top+ps, left:left+ps]
            if lat_hr is not None:
                lat_hr = lat_hr[top:top+ps] if lat_hr.ndim == 1 else lat_hr[top:top+ps, left:left+ps]
            if lon_lr is not None:
                lon_lr = lon_lr[lr_left:lr_left+lr_ps] if lon_lr.ndim == 1 else lon_lr[lr_top:lr_top+lr_ps, lr_left:lr_left+lr_ps]
            if lat_lr is not None:
                lat_lr = lat_lr[lr_top:lr_top+lr_ps] if lat_lr.ndim == 1 else lat_lr[lr_top:lr_top+lr_ps, lr_left:lr_left+lr_ps]
        else:
            sample_idx = idx

        filename = self.filenames[sample_idx] if self.filenames is not None else None

        return {
            'lon_hr': lon_hr,
            'lat_hr': lat_hr,
            'lon_lr': lon_lr,
            'lat_lr': lat_lr,
            'filename': filename,
            'dyn_vars': self.dyn_vars,
        }
