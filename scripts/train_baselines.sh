#!/bin/bash
# Baseline模型训练启动脚本

echo "=========================================="
echo "启动Baseline模型训练"
echo "=========================================="

# 检查GPU可用性
nvidia-smi

echo ""
echo "准备启动以下baseline模型训练："
echo "1. EDSR (GPU 0,1,2,3)"
echo "2. UNet2d (GPU 0,1,2,3)"
echo "3. SwinIR (GPU 0,1,2,3)"
echo ""

# 创建输出目录
mkdir -p outputs/nz_wavefield_edsr_xyz_4x
mkdir -p outputs/nz_wavefield_unet2d_xyz_4x
mkdir -p outputs/nz_wavefield_swinir_xyz_4x

# 训练目录
TRAIN_DIR="Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked"

echo "=========================================="
echo "启动 EDSR 训练 (GPU 0,1)..."
echo "=========================================="
cd $TRAIN_DIR
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29500 \
    main.py --config ../../../configs/nz_wavefield_edsr_xyz_4x.yaml \
    > ../../../outputs/nz_wavefield_edsr_xyz_4x/train.log 2>&1 &
EDSR_PID=$!
echo "EDSR 训练已启动 (PID: $EDSR_PID)"
cd - > /dev/null

sleep 10

echo ""
echo "=========================================="
echo "启动 UNet2d 训练 (GPU 2,3)..."
echo "=========================================="
cd $TRAIN_DIR
CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 --master_port=29501 \
    main.py --config ../../../configs/nz_wavefield_unet2d_xyz_4x.yaml \
    > ../../../outputs/nz_wavefield_unet2d_xyz_4x/train.log 2>&1 &
UNET_PID=$!
echo "UNet2d 训练已启动 (PID: $UNET_PID)"
cd - > /dev/null

sleep 10

echo ""
echo "=========================================="
echo "启动 SwinIR 训练 (稍后启动，避免与EDSR冲突)..."
echo "=========================================="
echo "建议等待EDSR训练稳定后手动启动SwinIR："
echo "  cd Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked"
echo "  CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29502 \\"
echo "    main.py --config ../../../configs/nz_wavefield_swinir_xyz_4x.yaml"

echo ""
echo "=========================================="
echo "所有训练任务已启动！"
echo "=========================================="
echo "EDSR PID: $EDSR_PID"
echo "UNet2d PID: $UNET_PID"
echo "SwinIR PID: $SWINIR_PID"
echo ""
echo "监控训练进度："
echo "  tail -f outputs/nz_wavefield_edsr_xyz_4x/train.log"
echo "  tail -f outputs/nz_wavefield_unet2d_xyz_4x/train.log"
echo "  tail -f outputs/nz_wavefield_swinir_xyz_4x/train.log"
echo ""
echo "查看GPU使用："
echo "  watch -n 1 nvidia-smi"
echo ""
echo "停止训练："
echo "  kill $EDSR_PID $UNET_PID $SWINIR_PID"
