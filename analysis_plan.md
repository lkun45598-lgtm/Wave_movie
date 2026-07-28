# 地震波场超分辨率分析计划

## 已完成
- [x] Resshift模型训练（max_frame=80）
- [x] 基础评估指标（PSNR/SSIM/RMSE）
- [x] 归一化空间vs物理空间对比
- [x] 批量推理优化（batch_size=128）

## 待完成任务

### Phase 1: 详细分析与可视化（优先级：高）

#### 1.1 逐帧质量分析
```python
# scripts/analyze_per_frame_quality.py
- 输入：testset_metrics.csv（包含每个样本的frame_id）
- 分析：
  * 各帧的PSNR/SSIM分布（0-79帧）
  * 识别困难帧（低质量帧）
  * 各通道的帧级差异
- 输出：
  * frame_quality_analysis.png（质量随帧号变化）
  * frame_quality_stats.csv
```

**预期发现**：验证70-79帧是否确实更难重建

#### 1.2 误差空间分布分析
```python
# scripts/analyze_spatial_error.py
- 随机选取10个样本
- 计算SR-HR的误差图
- 分析误差的空间模式（边缘/中心/高梯度区域）
- 输出：
  * spatial_error_heatmaps.png
  * error_statistics_by_region.csv
```

#### 1.3 典型样本可视化
```python
# scripts/visualize_samples.py
- 选择best/median/worst样本各5个
- 绘制LR/SR/HR/Error四联图
- 各通道分别可视化
- 输出：
  * sample_visualization_best.png
  * sample_visualization_median.png
  * sample_visualization_worst.png
```

#### 1.4 频谱分析
```python
# scripts/analyze_frequency.py
- FFT分析SR和HR的频谱
- 对比高频/低频恢复能力
- 输出：
  * frequency_analysis.png
  * frequency_recovery_metrics.csv
```

### Phase 2: Baseline对比（优先级：高）

#### 2.1 插值Baseline
```python
# scripts/run_interpolation_baseline.py
- Bicubic插值
- Lanczos插值
- 评估相同的测试集
- 输出：baseline_interpolation_results.csv
```

**预期**：Resshift应该显著优于插值方法

#### 2.2 CNN Baseline
```bash
# 训练EDSR模型（如果代码库支持）
# 或使用已有的EDSR checkpoint
# 评估并对比
```

#### 2.3 其他扩散模型Baseline
```bash
# 训练DDPM/SR3（如果代码库支持）
# 对比不同扩散模型的效果
```

### Phase 3: 物理一致性分析（优先级：中）

#### 3.1 散度分析
```python
# scripts/analyze_divergence.py
- 计算速度场的散度：∇·v = ∂vx/∂x + ∂vy/∂y + ∂vz/∂z
- 对比SR和HR的散度分布
- 评估物理约束的满足程度
- 输出：
  * divergence_analysis.png
  * divergence_metrics.csv
```

#### 3.2 能量分析
```python
# scripts/analyze_energy.py
- 计算动能密度：E = 0.5 * (vx² + vy² + vz²)
- 对比SR和HR的能量分布
- 输出：
  * energy_analysis.png
  * energy_conservation_metrics.csv
```

### Phase 4: 消融研究（优先级：低）

#### 4.1 训练数据量影响
- 训练50%/75%数据的模型
- 评估数据量对性能的影响

#### 4.2 Patch size影响
- 测试不同patch_size（32/64/128）
- 评估计算效率vs性能权衡

#### 4.3 采样步数影响
- 测试不同的diffusion采样步数
- 评估速度vs质量权衡

---

## 建议优先级

**本周内完成**：
1. ✅ 逐帧质量分析（了解模型在不同帧的表现）
2. ✅ 典型样本可视化（直观展示重建效果）
3. ✅ 插值Baseline对比（验证深度学习的必要性）

**下周完成**：
4. 误差空间分布分析
5. CNN Baseline对比
6. 频谱分析

**可选**：
7. 物理一致性分析
8. 消融研究
