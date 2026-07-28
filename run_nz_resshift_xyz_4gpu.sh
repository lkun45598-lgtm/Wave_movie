#!/bin/bash
# NZ Wavefield ResShift XYZ三通道联合训练 - 4卡DDP (物理GPU 3,4,5,7)
set -e

PHYS_GPUS="3,4,5,7"
NPROC=4
PROJECT_ROOT="/data1/user/lz/wave_movie_new"
TRAINING_DIR="${PROJECT_ROOT}/Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked"
CONFIG="${PROJECT_ROOT}/configs/nz_wavefield_resshift_xyz_4x.yaml"
OUTPUT_DIR="${PROJECT_ROOT}/outputs/nz_wavefield_resshift_xyz_4x_$(date +%Y%m%d_%H%M%S)"

echo "========================================"
echo "NZ Wavefield ResShift XYZ 4-GPU DDP"
echo "========================================"
echo "物理GPU: ${PHYS_GPUS}"
echo "配置: ${CONFIG}"
echo "输出: ${OUTPUT_DIR}"
echo ""

mkdir -p "$OUTPUT_DIR"
cp "$CONFIG" "${OUTPUT_DIR}/config.yaml"
sed -i "s|log_dir:.*$|log_dir: ${OUTPUT_DIR}|g" "${OUTPUT_DIR}/config.yaml"
sed -i "s|saving_path:.*$|saving_path: ${OUTPUT_DIR}|g" "${OUTPUT_DIR}/config.yaml"

# DDP环境变量
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_BLOCKING_WAIT=1
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=${PHYS_GPUS}

cd "$TRAINING_DIR"
echo "启动训练..."
torchrun --nproc_per_node=${NPROC} main_ddp.py \
  --config "${OUTPUT_DIR}/config.yaml" \
  2>&1 | tee "${OUTPUT_DIR}/training.log"

echo ""
echo "训练完成! 输出: ${OUTPUT_DIR}"
