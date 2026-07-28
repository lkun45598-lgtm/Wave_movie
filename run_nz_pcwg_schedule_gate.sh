#!/bin/bash
set -euo pipefail

PHYS_GPUS="${PHYS_GPUS:-0,1,2,3}"
NPROC=4
PROJECT_ROOT="/data1/user/lz/wave_movie_new"
BASE_CONFIG="${PROJECT_ROOT}/configs/nz_wavefield_wavelet_resshift_xyz_4x_v4.yaml"
GATE_DIR="${PCWG_GATE_DIR:-${PROJECT_ROOT}/outputs/pcwg_schedule_gate}"
GENERATOR="${PROJECT_ROOT}/tools/generate_pcwg_schedule_configs.py"

mkdir -p "${GATE_DIR}"
python "${GENERATOR}" generate \
  --base-config "${BASE_CONFIG}" \
  --output-dir "${GATE_DIR}"

export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_BLOCKING_WAIT=1
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${PHYS_GPUS}"

for CANDIDATE in S0 S1 S2 S3 S4; do
  RUN_DIR="${GATE_DIR}/${CANDIDATE}"
  echo "Running validation-only PCWG schedule ${CANDIDATE} on physical GPUs ${PHYS_GPUS}"
  torchrun --nproc_per_node="${NPROC}" "${GENERATOR}" train-validation-only \
    --config "${RUN_DIR}/config.yaml" \
    --output-dir "${RUN_DIR}" \
    2>&1 | tee "${RUN_DIR}/training_validation_only.log"
done

python "${GENERATOR}" select \
  --gate-dir "${GATE_DIR}" \
  --output "${GATE_DIR}/schedule_selection.json"

echo "Validation-only schedule selection written to ${GATE_DIR}/schedule_selection.json"
