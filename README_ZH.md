# 新西兰波场 Wavelet-ResShift 空间超分辨率

本仓库提供新西兰地震波场四倍空间超分辨率研究的模型实现、实验配置、评估结果与可视化图件。对比方法包括 Bicubic、EDM、FNO、U-Net 与 Wavelet-ResShift。

## 任务说明

- 原始 LR 输入：`50 × 37 × 3`
- HR 输出：`200 × 148 × 3`
- 物理分量：`Vx`、`Vy`、`Vz`
- 空间放大倍率：每个空间方向 4×
- 训练帧范围：第 5–59 帧
- 数据划分：按事件划分训练、验证和测试集

本任务是**同一时刻的空间超分辨率重建**，不是预测未来几百秒的时间外推任务。

## 最佳结果

500 个完整测试波场上的指标如下：

| 范围 | PSNR (dB) | 相关系数 | RMSE | 标准差比 |
|---|---:|---:|---:|---:|
| 三分量整体 | 35.3965 | 0.8953 | 6.6737 × 10⁻⁴ | 0.8142 |
| `Vy` 分量 | 35.9020 | 0.9157 | 5.3848 × 10⁻⁴ | 0.8200 |

最佳模型参数量为 50.851248M，使用两张 GPU 进行 DDP 训练，共 410 个 epoch。完整训练阶段耗时约 2 小时 7 分 36 秒；500 个完整波场的推理与评估约 6 分 25 秒，平均约 0.77 秒/完整波场。

## 快速使用

```bash
pip install -r requirements.txt

DATASET_ROOT=/path/to/dataset \
SOURCE_INFO_PATH=/path/to/source_information.txt \
PHYS_GPUS=0,1 \
bash scripts/train_wavelet_resshift_v5.sh
```

最佳模型的可移植配置位于 `configs/nz_wavefield_wavelet_resshift_xyz_4x_v5_f5to59.yaml`；实际完成训练时保存的原始配置位于 `results/metadata/training_config_exact.yaml`。数据结构、复现实验和权重说明分别见 `docs/DATASET.md`、`docs/REPRODUCIBILITY.md` 与 `MODEL_WEIGHTS.md`。

最终图片位于 `results/figures/`。图中 LR 为原始低分辨率输入，不是 Bicubic；误差统一使用绝对误差 `|prediction − HR|`；横纵轴为以 km 表示的投影坐标。
