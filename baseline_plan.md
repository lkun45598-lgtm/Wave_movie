# 地震波场超分辨率 Baseline 对比方案

## 目标模型
**Resshift (max_frame=80)** - 当前最佳模型
- Test PSNR: 43.90 dB (归一化), 32.42 dB (物理)
- Test SSIM: 0.917 (归一化), 0.997 (物理)

---

## Baseline 模型分类

### 1. 传统插值方法（快速验证baseline）
- [x] **Bicubic插值** - 最基础baseline
- [x] **Lanczos插值** - 高质量插值
- **优先级**: 高（快速实现，几分钟完成）

### 2. 经典CNN超分辨率模型
#### 2.1 EDSR (Enhanced Deep Residual Networks)
- **位置**: `models/EDSR/`
- **特点**: 经典残差网络，CVPR 2017 NTIRE冠军
- **优先级**: **高** (标准SR baseline)
- **训练时间**: 约1-2小时

#### 2.2 SwinIR (Swin Transformer for Image Restoration)
- **位置**: `models/swinIR/`
- **特点**: 基于Swin Transformer，ICCV 2021
- **优先级**: **高** (Transformer-based baseline)
- **训练时间**: 约2-3小时

#### 2.3 Swin_Transformer
- **位置**: `models/swin_Transformer/`
- **特点**: 纯Transformer架构
- **优先级**: 中
- **训练时间**: 约2-3小时

### 3. 扩散模型变体
#### 3.1 DDPM (Denoising Diffusion Probabilistic Models)
- **位置**: `models/ddpm/`
- **特点**: 基础扩散模型
- **优先级**: **高** (扩散模型baseline)
- **训练时间**: 约2-3小时

#### 3.2 SR3 (Image Super-Resolution via Iterative Refinement)
- **位置**: `models/sr3/`
- **特点**: 专门用于SR的扩散模型
- **优先级**: **高** (直接竞品)
- **训练时间**: 约2-3小时

#### 3.3 MG-DDPM (Multi-Grid DDPM)
- **位置**: `models/mg_ddpm/`
- **特点**: 多尺度扩散模型
- **优先级**: 中
- **训练时间**: 约3-4小时

#### 3.4 ReMiG
- **位置**: `models/remig/`
- **特点**: 最新的扩散模型变体
- **优先级**: 中
- **训练时间**: 约2-3小时

### 4. 科学计算/物理信息模型
#### 4.1 FNO (Fourier Neural Operator)
- **位置**: `models/fno/`
- **特点**: 频域算子学习
- **优先级**: 中 (科学计算领域常用)
- **训练时间**: 约1小时

#### 4.2 Galerkin Transformer
- **位置**: `models/galerkin/`
- **特点**: 结合Galerkin方法的Transformer
- **优先级**: 低
- **训练时间**: 约2小时

#### 4.3 M2NO (Multi-Modal Neural Operator)
- **位置**: `models/m2no/`
- **特点**: 多模态神经算子
- **优先级**: 低
- **训练时间**: 约1-2小时

#### 4.4 MWT (Multi-Wavelet Transform)
- **位置**: `models/MWT/`
- **特点**: 多小波变换网络
- **优先级**: 低
- **训练时间**: 约1-2小时

### 5. 其他模型
#### 5.1 HiNOTE
- **位置**: `models/HiNOTE/`
- **特点**: 层次化NOTE架构
- **优先级**: 低
- **训练时间**: 约2小时

#### 5.2 SRNO (Super-Resolution Neural Operator)
- **位置**: `models/sronet/`
- **特点**: 专门用于SR的神经算子
- **优先级**: 中
- **训练时间**: 约1-2小时

#### 5.3 Temporal3D UNet
- **位置**: `models/temporal3d/`
- **特点**: 时空3D卷积
- **优先级**: 低（如果只做单帧SR）
- **训练时间**: 约2小时

#### 5.4 UNet2d
- **位置**: `models/unet/`
- **特点**: 标准UNet架构
- **优先级**: 中 (经典baseline)
- **训练时间**: 约1小时

---

## 推荐的Baseline训练计划

### **Phase 1: 核心Baseline（必须）**
优先训练这些模型，用于论文主要对比：

1. **EDSR** - 经典CNN SR baseline
2. **SwinIR** - Transformer baseline
3. **DDPM** - 基础扩散模型baseline
4. **SR3** - 扩散SR专用baseline
5. **UNet2d** - 简单CNN baseline

**预计时间**: 2-3天（并行训练）

### **Phase 2: 补充Baseline（推荐）**
如果时间允许，增加这些对比：

6. **FNO** - 科学计算领域baseline
7. **SRNO** - 神经算子SR baseline
8. **Bicubic/Lanczos** - 传统插值

**预计时间**: 1-2天

### **Phase 3: 消融/补充（可选）**
9. **MG-DDPM** - 多尺度扩散
10. **ReMiG** - 最新扩散变体
11. **Swin_Transformer** - 纯Transformer

**预计时间**: 1-2天

---

## 训练配置

所有baseline使用**相同的训练配置**以确保公平对比：

```yaml
data:
  dataset_root: /data/Wavefield-modeling/nz_wavefield_xyz_4x_full
  max_frame: 80
  patch_size: 64
  sample_factor: 4
  normalize: true
  normalizer_type: PGN

train:
  epochs: 300
  batch_size: 32  # 根据模型调整
  learning_rate: 1e-4
  seed: 42
```

---

## 评估指标

所有模型统一评估以下指标：

### 1. 归一化空间指标（训练监控）
- PSNR (dB)
- SSIM
- RMSE

### 2. 物理空间指标（最终对比）
- PSNR (dB)
- SSIM
- RMSE (m/s)
- 各通道独立指标 (Vx/Vy/Vz)

### 3. 计算效率
- 训练时间 (hours)
- 推理时间 (ms/sample)
- 模型参数量 (M)
- 显存占用 (GB)

### 4. 视觉质量（可选）
- FID (Fréchet Inception Distance)
- LPIPS (Learned Perceptual Image Patch Similarity)

---

## 下一步行动

你想先训练哪些baseline模型？我建议：

**今天开始**：
1. EDSR（最经典，必须有）
2. UNet2d（简单快速）

**明天**：
3. SwinIR（Transformer代表）
4. DDPM或SR3（扩散模型对比）

每个模型的配置文件我可以帮你创建，然后并行训练节省时间。
