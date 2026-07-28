# HATZ Real LR 实验快速指南

## 📊 数据集信息

**位置**: `/data1/user/lz/wave_movie_new/outputs/hatz_oceannpy_realLR_vz_4x/`

**配对规则**: HR_i ↔ LR_{i-2} (时间偏移2帧)

**分辨率**:
- HR: 200×148 (原始201×151裁剪到能被4整除)
- LR: 50×37 (HR的1/4)
- 上采样因子: 4x

**数据划分**: 交叉分割（每5个样本中，训练:验证:测试 = 3:1:1）

**变量**: 仅Vz（垂直位移分量）

---

## 🚀 快速开始

### 方式1: 使用自动化脚本（推荐）

```bash
cd /data1/user/lz/wave_movie_new

# 训练EDSR模型（快速，2-3小时）
bash run_hatz_realLR_training.sh edsr 3

# 训练ResShift模型（慢但效果好，8-12小时）
bash run_hatz_realLR_training.sh resshift 4
```

### 方式2: 手动运行

```bash
cd /data1/user/lz/wave_movie_new/Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked

# EDSR训练
CUDA_VISIBLE_DEVICES=3 python main.py \
  --config /data1/user/lz/wave_movie_new/outputs/hatz_realLR_edsr_vz_4x/config.yaml \
  --mode train

# ResShift训练
CUDA_VISIBLE_DEVICES=4 python main.py \
  --config /data1/user/lz/wave_movie_new/outputs/hatz_realLR_resshift_vz_4x/config.yaml \
  --mode train
```

---

## 📈 训练配置对比

| 配置项 | EDSR | ResShift |
|--------|------|----------|
| **训练轮数** | 500 | 200 |
| **Batch Size** | 64 | 32 |
| **评估频率** | 每25轮 | 每20轮 |
| **检查点频率** | 每100轮 | 每50轮 |
| **学习率** | 1e-4 | 5e-5 |
| **显存需求** | ~6GB | ~12GB |
| **预计时间** | 2-3小时 | 8-12小时 |
| **模型类型** | CNN | 扩散模型 |

---

## 🎯 预测与评估

### 生成预测结果

```bash
cd /data1/user/lz/wave_movie_new/Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked

# 使用最佳模型预测
python main.py \
  --config <输出目录>/config.yaml \
  --mode predict
```

预测结果保存在: `<输出目录>/predictions/`

### 可视化工具

```bash
cd /data1/user/lz/wave_movie_new

# 可视化预测结果
python tools/hatz_viz_results.py

# 完整测试集评估
python tools/hatz_eval_fulltest.py
```

---

## 📂 输出目录结构

```
outputs/hatz_realLR_<model>_vz_4x_<timestamp>/
├── config.yaml              # 训练配置
├── training.log             # 训练日志
├── best_model.pth           # 最佳模型
├── checkpoint_epoch_XXX.pth # 定期检查点
├── predictions/             # 预测结果（predict模式）
│   ├── test/
│   └── metrics.json
└── training_metrics.json    # 训练指标历史
```

---

## 🔍 数据集验证

运行验证脚本检查数据集完整性：

```bash
python tools/validate_hatz_realLR_dataset.py
```

---

## ⚙️ 高级选项

### 多GPU训练

修改配置文件：
```yaml
train:
  distribute: true
  distribute_mode: DDP
  device_ids: [3, 4]  # 使用GPU 3和4
```

运行：
```bash
cd Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked
CUDA_VISIBLE_DEVICES=3,4 python main_ddp.py --config <config_path>
```

### 从检查点恢复训练

修改配置：
```yaml
train:
  load_ckpt: true
  ckpt_path: /path/to/checkpoint_epoch_100.pth
```

### 调整训练参数

关键参数位置（config.yaml）：
- `data.train_batchsize`: 批次大小
- `data.patch_size`: 训练块大小
- `train.epochs`: 训练轮数
- `optimize.lr`: 学习率
- `train.use_amp`: 混合精度训练（建议保持true）

---

## 📊 监控训练

### 实时查看日志

```bash
tail -f <输出目录>/training.log
```

### 监控GPU使用

```bash
watch -n 1 nvidia-smi
```

### 检查训练进度

训练过程中会定期输出：
- 训练损失（每个batch）
- 验证指标（RMSE, MAE, PSNR, SSIM）
- 最佳模型更新信息

---

## 🐛 常见问题

### 1. 显存不足 (OOM)

解决方案：
- 减少 `train_batchsize`（如64→32→16）
- 减少 `patch_size`（如64→48→32）
- 启用 `gradient_checkpointing: true`
- 确认 `use_amp: true`（混合精度）

### 2. 训练速度慢

优化：
- 增加 `data.num_workers`（如4→8）
- 确认 `use_amp: true`
- 检查是否使用了SSD存储数据

### 3. 损失不收敛

检查：
- 学习率是否过大（降低10倍试试）
- 数据归一化是否正常（`normalizer_type: PGN`）
- 检查数据集完整性

### 4. 验证集性能不提升

调整：
- 增加 `train.patience`（早停耐心）
- 调整学习率衰减策略
- 尝试不同的模型架构

---

## 📚 相关文档

- 数据预处理: `tools/hatz_build_oceannpy_realLR.py`
- 数据源缓存: `tools/hatz_cache.py`
- 配对验证: `tools/hatz_verify_pairing.py`
- 主README: `README.md`

---

## 🎓 实验建议

1. **先跑EDSR烟雾测试**（缩短epochs到50）验证流程
2. **完整训练EDSR**作为基线（500 epochs）
3. **训练ResShift**追求更好效果（200 epochs）
4. **对比分析**两个模型的预测结果
5. **可视化频谱**（使用plot/工具）

---

## 📞 需要帮助？

查看训练框架文档：
```bash
cd Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked
python main.py --help
python list_models.py  # 列出所有可用模型
```
