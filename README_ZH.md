# Wavelet-ResShift 地震波场空间超分辨率

本仓库提供从原生粗网格数值模拟重建新西兰细网格三分量地震波场所需的训练、推理、评估和 baseline 代码。

## 任务定义

- 输入：单个时刻的原生粗网格 `50 x 37 x 3` 波场（`Vx`、`Vy`、`Vz`）
- 输出：同一物理时刻的 `200 x 148 x 3` 细网格波场
- 空间倍率：两个水平方向均为 4 倍
- 训练帧：第 5-59 帧
- 测试集：训练阶段未见的 23 个事件，共 1,265 个波场快照

低分辨率输入来自独立运行的粗网格数值模拟，不是对细网格目标进行人工降采样。最终主模型采用单帧输入和单帧输出；`t_norm` 是当前快照的物理时间条件，不代表多帧时序融合或未来预测。

## 最终模型

权威配置为 [`configs/nz_wavefield_wavelet_resshift_xyz_4x_v5_f5to59.yaml`](configs/nz_wavefield_wavelet_resshift_xyz_4x_v5_f5to59.yaml)，包括：

- 15 步残差迁移扩散；
- 三个速度分量的一层 Haar 小波表示；
- 使用 DWT/IWT 完成 U-Net 内部特征尺度变化；
- 归一化 `x/y/t` 条件图；
- 权重为 `[1.0, 1.5, 1.5, 1.35]` 的小波子带加权 MSE；
- 权重为 `0.1` 的小波 relative-L2；
- 权重为 `1.0` 的物理域 L1。

最终模型不包含震源相对位置图、波前注意力、joint mixers 或结构损失。模型注册名为 `WaveletResshift`，去噪网络为 `models.resshift.models.unet.UNetModelSwinWavelet`。

最终对比模型包括 Bicubic、EDM、FNO、U-Net、EDSR、MWCNN、SwinIR、HAT、DRCT 和 Wavelet-ResShift。完整指标见 [`docs/FINAL_MODEL_METRICS_SUMMARY.md`](docs/FINAL_MODEL_METRICS_SUMMARY.md)。大型预测数组和模型权重不纳入 Git。

## 快速开始

先安装与本机 CUDA 匹配的 PyTorch，再安装其余依赖：

```bash
pip install -r requirements.txt
```

训练主模型：

```bash
DATASET_ROOT=/path/to/nz_wavefield_event_split \
PHYS_GPUS=0,1 \
NPROC=2 \
bash scripts/train_wavelet_resshift_v5.sh
```

训练 baseline：

```bash
DATASET_ROOT=/path/to/nz_wavefield_event_split \
bash scripts/run_deep_baseline.sh edsr 0 400
```

生成最终六组消融配置：

```bash
python scripts/generate_final_ablation_configs.py
```

六组实验分别为完整模型、原始空间域 ResShift、移除 `x/y/t`、统一子带 MSE、移除 relative-L2 和移除物理域 L1。已经停止的 `t_only/xy_only` 不属于最终论文消融。

数据组织、复现实验和权重策略分别见 [`docs/DATASET.md`](docs/DATASET.md)、[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) 和 [`MODEL_WEIGHTS.md`](MODEL_WEIGHTS.md)。
