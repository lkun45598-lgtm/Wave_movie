#!/usr/bin/env python3
"""
构建 Wavefield-modeling 数据集为 OceanNPY 格式用于SR训练

数据源: /data/Wavefield-modeling/
- 细网格-6901核时/ (HR): 151×201 网格, 30351节点
- 粗网格-419核时/ (LR): 41×51 网格, 2091节点
- 156个震源, 100帧/震源, 4个分量(Total/X/Y/Z)

输出: OceanNPY格式数据集
- HR: 200×148 (裁剪到能被4整除)
- LR: 50×37 (重采样到HR的1/4)
- 上采样因子: 4x
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
import re
import random
from scipy.interpolate import RegularGridInterpolator
from tqdm import tqdm


def _parse_frame_number(path: str) -> int:
    """从 AVS_movie_000006.dat 提取原始帧号 6"""
    m = re.search(r"AVS_movie_(\d+)\.dat", os.path.basename(path))
    return int(m.group(1)) if m else -1


def load_frame(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """加载AVS帧数据并重构为规则网格"""
    a = np.loadtxt(path)
    x, y, z = a[:, 0], a[:, 1], a[:, 2]

    # 四舍五入到0.1精度
    rx, ry = np.round(x, 1), np.round(y, 1)
    ux, uy = np.unique(rx), np.unique(ry)

    # 映射到网格
    xi = np.searchsorted(ux, rx)
    yi = np.searchsorted(uy, ry)

    grid = np.full((len(uy), len(ux)), np.nan, dtype=np.float64)
    grid[yi, xi] = z

    assert not np.isnan(grid).any(), f"非规则网格: {path}"

    return ux, uy, grid.astype(np.float32)


def interpolate_to_physical_grid(
    array: np.ndarray,
    source_x: np.ndarray,
    source_y: np.ndarray,
    target_x: np.ndarray,
    target_y: np.ndarray,
) -> np.ndarray:
    """把粗网格场插值到与裁剪 HR 完全相同的物理范围。"""
    if target_x[0] < source_x[0] or target_x[-1] > source_x[-1]:
        raise ValueError("HR target x coordinates fall outside the LR domain")
    if target_y[0] < source_y[0] or target_y[-1] > source_y[-1]:
        raise ValueError("HR target y coordinates fall outside the LR domain")

    target_xx, target_yy = np.meshgrid(target_x, target_y, indexing="xy")
    target_points = np.column_stack((target_yy.ravel(), target_xx.ravel()))
    interpolator = RegularGridInterpolator(
        (source_y, source_x),
        array,
        method="linear",
        bounds_error=True,
    )
    return interpolator(target_points).reshape(len(target_y), len(target_x)).astype(np.float32)


def _load_component_pairs(
    source_name,
    hr_dir,
    lr_dir,
    component,
    hr_shape,
    lr_shape,
    offset,
    min_frame,
    max_frame_exclusive,
    reuse_hr_root=None,
    source_split=None,
):
    """加载一个事件/分量的同物理网格 HR/LR 帧对。"""
    hr_path = os.path.join(hr_dir, source_name, component)
    lr_path = os.path.join(lr_dir, source_name, component)

    if not os.path.exists(hr_path) or not os.path.exists(lr_path):
        raise FileNotFoundError(f"缺失通道目录: {source_name}/{component}")

    hr_files = {
        _parse_frame_number(path): path
        for path in glob.glob(os.path.join(hr_path, "AVS_movie_*.dat"))
    }
    lr_files = {
        _parse_frame_number(path): path
        for path in glob.glob(os.path.join(lr_path, "AVS_movie_*.dat"))
    }

    if not hr_files or not lr_files:
        raise FileNotFoundError(f"无数据: {source_name}/{component}")

    hr_candidates = sorted(
        frame
        for frame in hr_files
        if frame >= min_frame
        and (max_frame_exclusive is None or frame < max_frame_exclusive)
        and frame - offset in lr_files
    )
    if not hr_candidates:
        raise ValueError(
            f"帧范围内无可配对数据: {source_name}/{component}, "
            f"range=[{min_frame}, {max_frame_exclusive}), offset={offset}"
        )

    hx, hy, first_hr = load_frame(hr_files[hr_candidates[0]])
    lx, ly, first_lr = load_frame(lr_files[hr_candidates[0] - offset])
    if first_hr.shape[0] < hr_shape[0] or first_hr.shape[1] < hr_shape[1]:
        raise ValueError(f"HR网格小于目标尺寸: {first_hr.shape} < {hr_shape}")

    target_hr_x = hx[:hr_shape[1]]
    target_hr_y = hy[:hr_shape[0]]
    target_lr_x = np.linspace(target_hr_x[0], target_hr_x[-1], lr_shape[1])
    target_lr_y = np.linspace(target_hr_y[0], target_hr_y[-1], lr_shape[0])

    pairs = {}
    for hr_frame in hr_candidates:
        lr_frame = hr_frame - offset
        frame_lr_x, frame_lr_y, lr_grid = load_frame(lr_files[lr_frame])
        if not (np.array_equal(frame_lr_x, lx) and np.array_equal(frame_lr_y, ly)):
            raise ValueError(f"帧间网格坐标发生变化: {source_name}/{component}/{hr_frame}")
        if reuse_hr_root is None:
            frame_hr_x, frame_hr_y, hr_grid = load_frame(hr_files[hr_frame])
            if not (np.array_equal(frame_hr_x, hx) and np.array_equal(frame_hr_y, hy)):
                raise ValueError(
                    f"帧间 HR 网格坐标发生变化: {source_name}/{component}/{hr_frame}"
                )
            hr_aligned = hr_grid[:hr_shape[0], :hr_shape[1]].astype(
                np.float32, copy=False
            )
        else:
            var_name = component_to_varname(component)
            reuse_path = Path(reuse_hr_root) / source_split / "hr" / var_name / (
                f"{source_name}_{hr_frame:06d}.npy"
            )
            if not reuse_path.exists():
                raise FileNotFoundError(f"复用 HR 文件不存在: {reuse_path}")
            hr_aligned = str(reuse_path.resolve())
        lr_aligned = interpolate_to_physical_grid(
            lr_grid, lx, ly, target_lr_x, target_lr_y
        )
        pairs[hr_frame] = (hr_aligned, lr_aligned)

    grid_info = {
        "hx": target_hr_x.astype(np.float32),
        "hy": target_hr_y.astype(np.float32),
        "lx": target_lr_x.astype(np.float32),
        "ly": target_lr_y.astype(np.float32),
    }
    return pairs, grid_info


def process_source(args):
    """处理单个震源的所有帧和所有请求的通道，保证各通道帧对齐"""
    (
        source_name,
        hr_dir,
        lr_dir,
        components,
        hr_shape,
        lr_shape,
        offset,
        min_frame,
        max_frame_exclusive,
        reuse_hr_root,
        source_split,
    ) = args

    per_comp = {}
    grid_info = None
    try:
        for comp in components:
            comp_pairs, gi = _load_component_pairs(
                source_name,
                hr_dir,
                lr_dir,
                comp,
                hr_shape,
                lr_shape,
                offset,
                min_frame,
                max_frame_exclusive,
                reuse_hr_root,
                source_split,
            )
            per_comp[comp] = comp_pairs
            if grid_info is None:
                grid_info = gi
    except Exception as e:
        return None, f"{source_name}: {e}"

    common_hr_frames = sorted(set.intersection(*(set(per_comp[c]) for c in components)))

    # 每个样本收集所有通道的数据和原始帧号信息，保留时间对应关系
    pairs = []
    for hr_frame in common_hr_frames:
        sample = {
            "source": source_name,
            "hr_frame": hr_frame,
            "lr_frame": hr_frame - offset,
            "data": {comp: per_comp[comp][hr_frame] for comp in components},
        }
        pairs.append(sample)

    return {
        "source": source_name,
        "pairs": pairs,
        **grid_info,
    }, None


def component_to_varname(component):
    return "Vz" if component == "Z" else f"V{component.lower()}"


def main():
    parser = argparse.ArgumentParser(description="构建Wavefield-modeling SR数据集")
    parser.add_argument("--hr-dir", default="/data/Wavefield-modeling/细网格-6901核时",
                        help="细网格(HR)目录")
    parser.add_argument("--lr-dir", default="/data/Wavefield-modeling/粗网格-419核时",
                        help="粗网格(LR)目录")
    parser.add_argument("--output-root",
                        default="/data1/user/lz/wave_movie_new/outputs/wavefield_modeling_vz_4x",
                        help="输出根目录")
    parser.add_argument("--components", nargs="+", default=["Z"],
                        choices=["X", "Y", "Z", "Total"],
                        help="速度分量列表，多个通道联合时保证帧对齐，如: --components X Y Z")
    parser.add_argument("--scale", type=int, default=4, help="上采样因子")
    parser.add_argument("--offset", type=int, default=0, help="HR-LR时间偏移(0=同时刻对应)")
    parser.add_argument(
        "--target-frame-filenames",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "偏移配对时仍使用目标 HR 帧号命名文件，例如 HR_000005/LR_000003 "
            "统一保存为 source_000005.npy；适合需要从文件名解析目标时刻和震源名的训练器"
        ),
    )
    parser.add_argument("--min-frame", type=int, default=3, help="保留的最小原始帧号")
    parser.add_argument(
        "--max-frame-exclusive", type=int, default=80,
        help="保留帧号上界（不包含，默认仅使用3..79帧）",
    )
    parser.add_argument("--max-sources", type=int, default=None, help="限制震源数量(调试用)")
    parser.add_argument("--workers", type=int, default=8, help="并行进程数")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="训练集比例")
    parser.add_argument("--valid-ratio", type=float, default=0.15, help="验证集比例")
    parser.add_argument("--seed", type=int, default=42, help="事件划分随机种子")
    parser.add_argument(
        "--split-by-source",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="按震源事件划分 train/valid/test（默认开启）",
    )
    parser.add_argument(
        "--reuse-hr-root",
        default=None,
        help="可选：复用已有、裁剪正确且事件划分相同的 HR npy，避免重复解析原始 HR 文本",
    )

    args = parser.parse_args()

    # 设置分辨率
    HR_H, HR_W = 200, 148  # 能被4整除
    LR_H, LR_W = HR_H // args.scale, HR_W // args.scale

    print("=" * 70)
    print("Wavefield-modeling SR数据集构建")
    print("=" * 70)
    print(f"HR目录: {args.hr_dir}")
    print(f"LR目录: {args.lr_dir}")
    print(f"输出目录: {args.output_root}")
    print(f"分量: {args.components}")
    print(f"HR形状: {HR_H}×{HR_W}")
    print(f"LR形状: {LR_H}×{LR_W}")
    print(f"上采样因子: {args.scale}x")
    print(f"时间偏移: {args.offset}")
    print(f"帧范围: [{args.min_frame}, {args.max_frame_exclusive})")
    print(f"按事件划分: {args.split_by_source}, seed={args.seed}")
    if args.reuse_hr_root:
        print(f"复用 HR: {args.reuse_hr_root}")
    print()

    if not args.split_by_source:
        raise ValueError("为避免同一地震事件泄漏到多个 split，必须启用 --split-by-source")
    if args.min_frame < 0:
        raise ValueError("--min-frame must be non-negative")
    if args.max_frame_exclusive is not None and args.max_frame_exclusive <= args.min_frame:
        raise ValueError("--max-frame-exclusive must be greater than --min-frame")
    test_ratio = 1.0 - args.train_ratio - args.valid_ratio
    if args.train_ratio <= 0 or args.valid_ratio <= 0 or test_ratio <= 0:
        raise ValueError("train/valid/test ratios must all be positive")

    # 只处理 HR/LR 同时存在的震源。
    hr_source_set = {
        d for d in os.listdir(args.hr_dir) if os.path.isdir(os.path.join(args.hr_dir, d))
    }
    lr_source_set = {
        d for d in os.listdir(args.lr_dir) if os.path.isdir(os.path.join(args.lr_dir, d))
    }
    hr_sources = sorted(hr_source_set & lr_source_set)
    ignored_hr_sources = sorted(hr_source_set - lr_source_set)
    if ignored_hr_sources:
        print(f"忽略 {len(ignored_hr_sources)} 个缺少 LR 的震源: {ignored_hr_sources}")

    if args.max_sources:
        hr_sources = hr_sources[:args.max_sources]

    print(f"发现 {len(hr_sources)} 个震源")
    if len(hr_sources) < 3:
        raise ValueError("按事件划分至少需要 3 个同时具有 HR/LR 的震源")

    shuffled_sources = list(hr_sources)
    random.Random(args.seed).shuffle(shuffled_sources)
    n_train_sources = int(len(shuffled_sources) * args.train_ratio + 0.5)
    n_valid_sources = int(len(shuffled_sources) * args.valid_ratio + 0.5)
    n_train_sources = max(1, min(n_train_sources, len(shuffled_sources) - 2))
    n_valid_sources = max(1, min(n_valid_sources, len(shuffled_sources) - n_train_sources - 1))
    split_sources = {
        "train": sorted(shuffled_sources[:n_train_sources]),
        "valid": sorted(shuffled_sources[n_train_sources:n_train_sources + n_valid_sources]),
        "test": sorted(shuffled_sources[n_train_sources + n_valid_sources:]),
    }
    source_to_split = {
        source: split for split, sources in split_sources.items() for source in sources
    }
    if args.reuse_hr_root and not Path(args.reuse_hr_root).is_dir():
        raise FileNotFoundError(f"--reuse-hr-root 不存在: {args.reuse_hr_root}")

    # 创建全新的输出目录，防止新旧空间网格数据混写。
    output_root = Path(args.output_root)
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"输出目录非空，拒绝覆盖或混写: {output_root}")

    # 创建输出目录
    var_names = [component_to_varname(c) for c in args.components]
    for split in ["train", "valid", "test"]:
        for res in ["hr", "lr"]:
            for var_name in var_names:
                os.makedirs(os.path.join(args.output_root, split, res, var_name), exist_ok=True)

    os.makedirs(os.path.join(args.output_root, "static_variables", "hr"), exist_ok=True)
    os.makedirs(os.path.join(args.output_root, "static_variables", "lr"), exist_ok=True)

    # 并行处理所有震源
    print(f"\n处理震源 (使用{args.workers}个进程)...")

    task_args = [
        (src, args.hr_dir, args.lr_dir, tuple(args.components),
         (HR_H, HR_W), (LR_H, LR_W), args.offset,
         args.min_frame, args.max_frame_exclusive,
         args.reuse_hr_root, source_to_split[src])
        for src in hr_sources
    ]

    hx = hy = lx = ly = None
    completed_sources = {split: [] for split in split_sources}
    sample_counts = {split: 0 for split in split_sources}
    frame_ids = {split: [] for split in split_sources}

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        future_to_src = {executor.submit(process_source, task): task[0] for task in task_args}

        for future in tqdm(as_completed(future_to_src), total=len(future_to_src), desc="处理震源"):
            result, error = future.result()
            if error:
                print(f"  ⚠️  {error}")
                continue
            if hx is None:
                hx = result["hx"]
                hy = result["hy"]
                lx = result["lx"]
                ly = result["ly"]
            split_name = source_to_split[result["source"]]
            completed_sources[split_name].append(result["source"])
            for sample in result["pairs"]:
                src = sample["source"]
                if args.target_frame_filenames or sample["hr_frame"] == sample["lr_frame"]:
                    stem = f"{src}_{sample['hr_frame']:06d}.npy"
                else:
                    stem = f"{src}_lr{sample['lr_frame']:06d}_{sample['hr_frame']:06d}.npy"

                for comp in args.components:
                    var_name = component_to_varname(comp)
                    hr_data, lr_data = sample["data"][comp]
                    hr_destination = Path(args.output_root) / split_name / "hr" / var_name / stem
                    if isinstance(hr_data, str):
                        hr_destination.symlink_to(hr_data)
                    else:
                        np.save(hr_destination, hr_data)
                    np.save(os.path.join(args.output_root, split_name, "lr", var_name, stem), lr_data)
                sample_counts[split_name] += 1
                frame_ids[split_name].append(sample["hr_frame"])

    if hx is None:
        raise RuntimeError("没有成功处理任何震源")

    print("\n数据划分:")
    for split_name in ("train", "valid", "test"):
        print(
            f"  {split_name}: {len(completed_sources[split_name])} 个事件, "
            f"{sample_counts[split_name]} 帧"
        )

    # 保存静态变量
    print("\n保存静态变量...")

    lon_hr = hx.astype(np.float32)
    lat_hr = hy.astype(np.float32)
    lon_lr = lx.astype(np.float32)
    lat_lr = ly.astype(np.float32)

    np.save(f"{args.output_root}/static_variables/hr/00_lon_rho.npy", lon_hr)
    np.save(f"{args.output_root}/static_variables/hr/10_lat_rho.npy", lat_hr)
    np.save(f"{args.output_root}/static_variables/hr/20_z.npy", np.zeros((HR_H, HR_W), np.float32))
    np.save(f"{args.output_root}/static_variables/hr/30_mask_rho.npy", np.ones((HR_H, HR_W), np.float32))

    np.save(f"{args.output_root}/static_variables/lr/00_lon_rho.npy", lon_lr)
    np.save(f"{args.output_root}/static_variables/lr/10_lat_rho.npy", lat_lr)
    np.save(f"{args.output_root}/static_variables/lr/20_z.npy", np.zeros((LR_H, LR_W), np.float32))
    np.save(f"{args.output_root}/static_variables/lr/30_mask_rho.npy", np.ones((LR_H, LR_W), np.float32))

    manifest = {
        "dataset": "nz_wavefield_xyz_4x_eventsplit_aligned_f80",
        "hr_root": str(Path(args.hr_dir).resolve()),
        "lr_root": str(Path(args.lr_dir).resolve()),
        "output_root": str(Path(args.output_root).resolve()),
        "components": list(args.components),
        "scale": args.scale,
        "hr_shape": [HR_H, HR_W],
        "lr_shape": [LR_H, LR_W],
        "frame_min_inclusive": args.min_frame,
        "frame_max_exclusive": args.max_frame_exclusive,
        "time_pairing": {"definition": "LR_t -> HR_t when offset=0", "offset": args.offset},
        "filename_convention": (
            "source_targetHRframe" if args.target_frame_filenames else "source_LRframe_HRframe"
        ),
        "spatial_alignment": {
            "method": "RegularGridInterpolator(linear)",
            "lr_target_extent": "cropped HR physical extent",
            "hr_x_range": [float(hx[0]), float(hx[-1])],
            "hr_y_range": [float(hy[0]), float(hy[-1])],
            "lr_x_range": [float(lx[0]), float(lx[-1])],
            "lr_y_range": [float(ly[0]), float(ly[-1])],
        },
        "seed": args.seed,
        "ratios": {"train": args.train_ratio, "valid": args.valid_ratio, "test": test_ratio},
        "splits": {},
        "ignored_hr_only_sources": ignored_hr_sources,
        "reused_hr_root": str(Path(args.reuse_hr_root).resolve()) if args.reuse_hr_root else None,
    }
    for split_name in ("train", "valid", "test"):
        split_frame_ids = frame_ids[split_name]
        manifest["splits"][split_name] = {
            "event_count": len(completed_sources[split_name]),
            "sample_count": sample_counts[split_name],
            "frame_min": min(split_frame_ids) if split_frame_ids else None,
            "frame_max": max(split_frame_ids) if split_frame_ids else None,
            "events": sorted(completed_sources[split_name]),
        }
    with open(os.path.join(args.output_root, "event_split_manifest.json"), "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print("✅ 数据集构建完成!")
    print("=" * 70)
    print(f"输出目录: {args.output_root}")
    print(f"HR形状: {HR_H}×{HR_W}")
    print(f"LR形状: {LR_H}×{LR_W}")
    print(
        "训练/验证/测试: "
        f"{sample_counts['train']}/{sample_counts['valid']}/{sample_counts['test']}"
    )
    print()
    print("下一步:")
    print(f"  1. 验证数据集: python tools/validate_wavefield_modeling_dataset.py")
    print(f"  2. 开始训练: bash run_wavefield_modeling_training.sh edsr 3")


if __name__ == "__main__":
    main()
