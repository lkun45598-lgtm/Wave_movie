# Baseline训练状态报告

## 当前状态（2026-07-23 05:47）

### ✅ 成功运行的模型

#### 1. EDSR (GPU 0)
- **状态**: ✅ 正在训练（Epoch 19/300）
- **PID**: 1102359
- **配置**: 
  - patch_size: 64
  - model_divisor: 16
  - scale: 4
  - distribute: false (单GPU)
- **训练速度**: ~2.4s/epoch, ~40-50 it/s
- **当前loss**: 0.0034

**监控命令**: `tail -f outputs/nz_wavefield_edsr_xyz_4x/train.log`

---

### ❌ 失败的模型

#### 2. UNet2d (GPU 1)
- **状态**: ❌ 训练失败
- **错误**: `ValueError: Model output shape (96, 32, 32, 3) cannot be reshaped to (96, 64, 64, 3)`
- **原因**: UNet2d模型输出32x32而不是64x64，说明模型没有正确实现4x上采样
- **需要**: 检查UNet2d模型定义，确保scale参数生效

#### 3. SwinIR (GPU 2)
- **状态**: ❌ 训练失败  
- **错误**: `ValueError: Model output shape (64, 32, 32, 3) cannot be reshaped to (64, 64, 64, 3)`
- **原因**: SwinIR模型输出32x32而不是64x64，上采样模块可能没有正确配置
- **需要**: 检查SwinIR模型定义和upscaler配置

---

## 问题分析

### 为什么EDSR成功而其他模型失败？

1. **EDSR**: 有明确的`scale: 4`参数，并且模型实现了正确的上采样
2. **UNet2d/SwinIR**: 虽然配置文件中有`scale`或`upscale`参数，但模型实际输出尺寸不对

### 输入输出尺寸

- **输入LR**: 16x16 (patch_size=64 / sample_factor=4)
- **期望输出HR**: 64x64 (16 × 4)
- **UNet2d实际输出**: 32x32 (只有2x上采样！)
- **SwinIR实际输出**: 32x32 (只有2x上采样！)

---

## 下一步行动

### 立即行动

1. **保持EDSR训练继续运行** - 这是目前唯一成功的baseline
2. **修复UNet2d配置** - 检查模型定义，确保scale=4生效
3. **修复SwinIR配置** - 检查upsampler参数

### 替代方案

如果UNet2d/SwinIR难以修复，可以考虑：

1. **训练其他baseline**:
   - FNO (Fourier Neural Operator)
   - SRNO (SR Neural Operator)  
   - SR3/DDPM (扩散模型)

2. **简化对比**:
   - 只用EDSR作为CNN baseline
   - 加上插值方法（Bicubic/Lanczos）
   - 这样就有：插值 vs EDSR vs Resshift 的对比

---

## 当前可用的对比数据

### Resshift (已完成)
- Test PSNR: 43.90 dB (归一化), 32.42 dB (物理)
- Test SSIM: 0.917 (归一化), 0.997 (物理)
- 训练时长: ~53分钟 (259 epochs, 4-GPU)

### EDSR (进行中)
- 预计完成时间: ~2.4s/epoch × 300 epochs = 12分钟
- 预计在 05:59 完成
- 届时将有完整的对比数据

---

## 监控命令

```bash
# 查看EDSR训练进度
tail -f outputs/nz_wavefield_edsr_xyz_4x/train.log

# 查看GPU使用
watch -n 1 nvidia-smi

# 查看EDSR是否还在运行
ps aux | grep 1102359

# 停止EDSR（如需要）
kill 1102359
```
