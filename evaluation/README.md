# Evaluation — WDM-paper metrics for NZ Wavefield 4× SR

复刻 Yi et al. 2026 (JGR:MLC, "Efficient Kilometer-Scale Precipitation Downscaling
with WDM") 的评估口径,用于 NZ 三分量地震波场 4× 超分辨率的模型对比。

## 指标(物理空间,逐通道 Vx/Vy/Vz 后平均,完整测试集 1265 样本)

| 指标 | 方向 | 说明 |
|---|---|---|
| MAE | ↓ | 平均绝对误差 |
| MSE | ↓ | 均方误差 |
| RMSE | ↓ | 均方根误差 |
| PSNR | ↑ | 固定 MAX = 全局 \|振幅\| 上限(见 threshold_stats.npy 的 `gmax`) |
| SSIM | ↑ | K=7 滑窗,data_range=gmax(已与 skimage 对拍,差 <0.002) |
| CSI | ↑ | 临界成功指数,阈值 = 全局 \|振幅\| 的 P90/P95/P99,多阈值平均 |
| HIMSE | ↓ | 高强度 MSE,阈值 = P99(仅在真值大振幅像素上算) |
| Quantile err | ↓ | \|振幅\| 分位数绝对误差,P68.3/P93.6/P97.5(与原文一致) |
| Spectral err | ↓ | 径向平均功率谱的 log10 距离 |

阈值适配说明:原文 CSI/HIMSE 用降水反射率的绝对 dBZ 阈值(20/40/50/65);
地震波场振幅尺度不同,改用数据驱动的 \|振幅\| 百分位(波前/大振幅区)。

## 目录

```
evaluation/
├── wdm_metrics/
│   ├── wdm_metrics.py        # 指标函数(MAE/MSE/RMSE/PSNR/SSIM/CSI/HIMSE/分位数/功率谱)
│   ├── eval_wdm_metrics.py   # 4 模型主评估(V5/EDM/UNet2d/FNO)
│   └── eval_bicubic.py       # Bicubic baseline
└── results/
    ├── threshold_stats.npy       # 全局 |amp| 统计(gmax + P90/P95/P99)
    ├── wdm_eval_results.json     # 4 模型结果(avg + per_channel)
    ├── bicubic_results.json      # bicubic 结果
    ├── per_sample_*.npz          # 每模型逐样本指标数组(画图/统计用,免重跑推理)
    └── full_eval_console_output.txt
```

## 复现

```bash
cd <project_root>
# 阈值统计已存 results/threshold_stats.npy;如需重算见脚本注释
CUDA_VISIBLE_DEVICES=<gpu> python evaluation/wdm_metrics/eval_wdm_metrics.py
CUDA_VISIBLE_DEVICES=<gpu> python evaluation/wdm_metrics/eval_bicubic.py
```

脚本路径均相对本文件解析,可从任意工作目录调用。模型 run 目录在
`eval_wdm_metrics.py` 顶部的 `MODELS` 列表中配置。

## 模型 checkpoint(f5to59 数据集)

| 名称 | run 目录 | 重建方式 |
|---|---|---|
| V5 (ours) | outputs/nz_wavefield_wavelet_resshift_xyz_4x_v5_f5to59_20260729_033341 | patch 拼接 |
| EDM | outputs/nz_wavefield_edm_xyz_4x_f5to59 | 全图扩散采样 |
| UNet2d | outputs/nz_wavefield_unet2d_xyz_4x_f5to59 | 全图回归 |
| FNO | outputs/nz_wavefield_fno2d_xyz_4x_highmodes_f5to59_20260729_095631 | 全图 |
