# Wavelet-Wavefront ResShift

小波域 ResShift 扩散模型，用于**三分量地震波场**（Vx / Vy / Vz）的 4× 空间超分辨率重建。
模型在一级 Haar 小波系数空间中运行 ResShift 扩散过程，并由一条**无参数的波前几何先验**
引导，从低分辨率（LR）波场中提取局部波前法向与相干度，用于约束重建的波前结构、相位与
偏振一致性。

- 输入 LR：`50 × 37 × 3`（H × W × 通道，通道在最后）
- 输出 HR：`200 × 148 × 3`（4× 上采样）
- 单一模型类：`WaveletWavefrontUNet`（Swin-UNet ResShift 骨干 + 波前引导）

> 本包是一份**自包含、可独立运行**的代码：不依赖包外任何模块。只要让 Python 能找到包根
> （直接运行包内 `main.py`，或把本目录加入 `PYTHONPATH`），即可训练 / 测试 / 预测。

---

## 快速开始

```bash
cd Resshift_wavelet

# 训练
python main.py --mode train   --config /path/to/config.yaml

# 测试（在测试集上评估指标）
python main.py --mode test    --config /path/to/config.yaml

# 预测（加载 best_model.pth，生成全图 SR 输出）
python main.py --mode predict --config /path/to/config.yaml

# 多卡分布式训练（DDP）
torchrun --nproc_per_node=<N> main_ddp.py --mode train --config /path/to/config.yaml
```

`--mode` 三个取值定义在 `config.py`：`train` / `test` / `predict`。

## 目录结构

```
Resshift_wavelet/
├── main.py                 单卡入口：解析 --mode/--config，构建 trainer，分派 train/test/predict
├── main_ddp.py             多卡 DDP 入口
├── config.py               命令行参数定义（--mode, --config）
│
├── trainers/               训练 / 评估逻辑（模型的“运行时”）
│   ├── base.py             BaseTrainer：数据加载、训练循环、评估、全图 patch 拼接重建
│   ├── resshift.py         ResshiftTrainer：ResShift 扩散训练/采样（继承 Base）
│   ├── wavelet_resshift.py WaveletResshiftTrainer：在 Haar 小波系数空间运行 ResShift
│   ├── wavelet_wavefront.py WaveletWavefrontTrainer：叠加相位/相干/偏振三项物理辅助损失（当前使用）
│   └── wavefront_losses.py  DTCWT 相位损失、波前相干损失、偏振一致性损失 + warmup 调度
│
├── forecastors/            推理封装（从 checkpoint 加载并对外提供 forecast 接口）
│   ├── base.py             BaseForecaster
│   └── resshift.py         ResshiftForecaster
│
├── models/
│   ├── __init__.py         模型 registry（本包按 config 的 target 串建模，dict 留空）
│   └── resshift/models/    ResShift 扩散 + 去噪骨干（自包含子包）
│       ├── wavelet_wavefront.py  ★ 主模型 WaveletWavefrontUNet + 全部波前引导积木
│       ├── unet.py               Swin-UNet 骨干（UNetModelSwin / UNetModelSwinWavelet 父类）
│       ├── swin_transformer.py   Swin Transformer 基础层
│       ├── wavelet.py            固定正交 Haar 正/逆变换（haar_dwt2d / haar_iwt2d）
│       ├── gaussian_diffusion.py ResShift/DDPM 扩散过程核心
│       ├── respace.py            时间步子采样（SpacedDiffusion）
│       ├── script_util.py        create_gaussian_diffusion 工厂
│       ├── basic_ops.py          时间步嵌入、归一化、zero_module 等算子
│       ├── losses.py             扩散似然损失辅助
│       ├── resample.py           扩散时间步重要性采样
│       ├── solvers.py            采样求解器
│       └── fp16_util.py          半精度训练辅助
│
├── datasets/
│   ├── __init__.py         数据集 registry
│   └── OceanNPY.py         NZ 波场 NPY 加载器：事件划分、PGN 归一化、patch 切片、条件通道拼接
│
└── utils/
    ├── loss.py             LpLoss / MaskedLpLoss / MaskedCompositeSRLoss / LossRecord
    ├── metrics.py          Evaluator / MaskedEvaluator（PSNR/SSIM/RMSE 等）+ get_obj_from_str
    ├── normalizer.py       UnitGaussian / Gaussian / PGN 逐点归一化器
    ├── sr.py               LR 退化算子（make_lr_blur）
    ├── helper.py           日志、随机种子、设备、config 读写
    └── ddp.py              分布式辅助（debug_barrier 等）
```

★ = 主模型所在文件。

## 模型结构

`WaveletWavefrontUNet` 的继承链：

```
UNetModelSwin              # Swin Transformer UNet 骨干
  └─ UNetModelSwinWavelet  # 在 Haar 小波系数空间运行（12 系数通道 / 18 LQ 通道）
       └─ WaveletWavefrontUNet   # ★ 叠加波前几何引导
```

在小波 Swin-UNet 基础上，`WaveletWavefrontUNet` 额外加入：

| 组件（子模块名） | 作用 |
|---|---|
| `noisy_/lq_/prediction_joint_mixer` | 跨分量、跨小波频带的联合修正（从恒等映射起步） |
| `wavefront_encoder` | 无参数结构张量：从 LR 物理场提取波前法向 + 相干度 |
| `encoder_/decoder_wavefront_attention` | 主干分辨率的重叠窗口波前注意力（编码器 / 移位解码器） |
| `bottleneck_wavefront_attention` | 瓶颈（最粗）分辨率的波前注意力 |
| `*_direction_gate` | 时间步门控（零初始化 adaLN）：大 t 强、小 t 弱地调制方向偏置 |

方向偏置沿波前法向惩罚位移、对切向位移不惩罚，且对特征向量符号不变。所有 `out_proj`
零初始化，因此这些引导分支在初始化时是精确恒等映射。

## 数据流水线

1. **加载**（`OceanNPY.py`）：读取按**事件划分**的 train/valid/test，HR `(N,200,148,3)`、
   LR `(N,50,37,3)`，通道为 Vx/Vy/Vz。
2. **归一化**：PGN（逐点高斯归一化），HR 与 LR 使用**独立统计量**，因此二者解码后的幅度
   尺度不同。`__getitem__` 时追加 6 个条件通道（归一化坐标 x/y、时间、震源相对位置等）。
3. **小波变换**（`wavelet.py`）：像素 → 一级 Haar 系数（band-major，`4×通道数`）。
4. **ResShift 扩散**：在小波系数空间做前向退化 + 反向采样，去噪骨干为 `WaveletWavefrontUNet`。
5. **逆小波 + 反归一化**：系数 → 像素 → 物理幅度，得到 HR 重建。
6. **全图重建**（`base.py: _reconstruct_full_image`）：测试/预测时对 patch 逐块推理并拼接
   成完整 `200×148` 全图，返回 `{'lr','hr','sr'}`。

## 配置文件

以 YAML 描述一次实验，关键字段：

```yaml
model:
  name: WaveletWavefront              # 选择 trainer（trainers/__init__.py 的 registry key）
resshift:
  model:
    target: models.resshift.models.wavelet_wavefront.WaveletWavefrontUNet   # 去噪骨干类
    params: { ... }                   # 模型超参（通道数、窗口大小、波前开关等）
  diffusion:
    target: models.resshift.models.script_util.create_gaussian_diffusion
    params: { ... }                   # 扩散调度（步数、schedule 等）
data:
  name: OceanNPY
  dataset_root: /path/to/dataset      # 事件划分数据集根目录
wavelet: { ... }                      # 小波标准化、频带权重、物理/辅助通道索引
wavefront:                            # 物理辅助损失（相位/相干/偏振）
  phase_weight: 0.002
  coherence_weight: 0.003
  polarization_weight: 0.001
  loss_delay_epochs: 5
  loss_warmup_epochs: 15
train: { ... }                        # epoch、优化器、AMP、DDP、保存路径等
```

模型**不经过** `models/__init__` 的 dict 构建，而是由 `utils.metrics.get_obj_from_str`
按 `target` 字符串实例化——因此新增/替换骨干只需改 config 的 `target`，无需注册。

## 从 checkpoint 加载并推理（示例）

```python
import yaml, torch
from trainers import _trainer_dict

args = yaml.safe_load(open("config.yaml"))
args["train"]["distribute"] = False          # 单卡
args["train"]["device"] = 0

trainer = _trainer_dict[args["model"]["name"]](args)     # WaveletWavefrontTrainer
sd = torch.load("best_model.pth", map_location="cpu")
sd = sd.get("model", sd.get("state_dict", sd))
trainer._unwrap().load_state_dict(sd)                    # missing=0 unexpected=0

with torch.no_grad():
    out = trainer._reconstruct_full_image(0)             # {'lr','hr','sr'}
```

## 依赖

PyTorch、NumPy、PyYAML、tqdm、timm（Swin 层）、pytorch_wavelets（DTCWT 相位损失）、
wandb（可选，训练日志）。

