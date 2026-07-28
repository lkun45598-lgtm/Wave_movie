#!/bin/bash
# NZ wavefield high-modes FNO2d XYZ training - 4-GPU DDP (physical GPUs 0,3,6,7)
set -e

PHYS_GPUS="0,3,6,7"
NPROC=4
PROJECT_ROOT="/data1/user/lz/wave_movie_new"
TRAINING_DIR="${PROJECT_ROOT}/Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked"
CONFIG="${PROJECT_ROOT}/configs/nz_wavefield_fno2d_xyz_4x_highmodes.yaml"
OUTPUT_DIR="${PROJECT_ROOT}/outputs/nz_wavefield_fno2d_xyz_4x_highmodes_$(date +%Y%m%d_%H%M%S)"

echo "========================================"
echo "NZ Wavefield FNO2d XYZ High-Modes 4-GPU DDP"
echo "========================================"
echo "Physical GPUs: ${PHYS_GPUS}"
echo "Config: ${CONFIG}"
echo "Output: ${OUTPUT_DIR}"
echo ""

mkdir -p "${OUTPUT_DIR}"
cp "${CONFIG}" "${OUTPUT_DIR}/config.yaml"
sed -i "s|log_dir:.*$|log_dir: ${OUTPUT_DIR}|g" "${OUTPUT_DIR}/config.yaml"
sed -i "s|saving_path:.*$|saving_path: ${OUTPUT_DIR}|g" "${OUTPUT_DIR}/config.yaml"

export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_BLOCKING_WAIT=1
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=${PHYS_GPUS}

cd "${TRAINING_DIR}"
echo "Starting training..."
torchrun --nproc_per_node=${NPROC} main_ddp.py \
  --config "${OUTPUT_DIR}/config.yaml" \
  2>&1 | tee "${OUTPUT_DIR}/training.log"

echo ""
echo "Training complete. Output: ${OUTPUT_DIR}"
