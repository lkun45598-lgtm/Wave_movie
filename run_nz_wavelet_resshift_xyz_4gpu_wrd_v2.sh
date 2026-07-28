#!/bin/bash
set -euo pipefail

PHYS_GPUS="${PHYS_GPUS:-1,3,6,7}"
NPROC=4
PROJECT_ROOT="/data1/user/lz/wave_movie_new"
TRAINING_DIR="${PROJECT_ROOT}/Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked"
CONFIG="${PROJECT_ROOT}/configs/nz_wavefield_wavelet_resshift_xyz_4x_wrd_v2.yaml"
OUTPUT_DIR="${PROJECT_ROOT}/outputs/nz_wavefield_wavelet_resshift_xyz_4x_wrd_v2_eventsplit_f80_$(date +%Y%m%d_%H%M%S)"

echo "========================================"
echo "NZ Wavefield WRD-Inspired Wavelet ResShift V2 (event split, frames < 80)"
echo "========================================"
echo "Physical GPUs: ${PHYS_GPUS}"
echo "Config: ${CONFIG}"
echo "Output: ${OUTPUT_DIR}"

mkdir -p "${OUTPUT_DIR}"
cp "${CONFIG}" "${OUTPUT_DIR}/config.yaml"
sed -i "s|log_dir:.*$|log_dir: ${OUTPUT_DIR}|g" "${OUTPUT_DIR}/config.yaml"
sed -i "s|saving_path:.*$|saving_path: ${OUTPUT_DIR}|g" "${OUTPUT_DIR}/config.yaml"

python "${PROJECT_ROOT}/tools/compute_nz_wavelet_stats.py" \
  --config "${OUTPUT_DIR}/config.yaml" \
  --output "${OUTPUT_DIR}/wavelet_stats.json" \
  2>&1 | tee "${OUTPUT_DIR}/wavelet_stats.log"

export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_BLOCKING_WAIT=1
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${PHYS_GPUS}"

cd "${TRAINING_DIR}"
torchrun --nproc_per_node="${NPROC}" main_ddp.py \
  --config "${OUTPUT_DIR}/config.yaml" \
  2>&1 | tee "${OUTPUT_DIR}/training.log"

echo "Training complete: ${OUTPUT_DIR}"
