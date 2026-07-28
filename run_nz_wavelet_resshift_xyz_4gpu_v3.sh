#!/bin/bash
set -euo pipefail

PHYS_GPUS="${PHYS_GPUS:-1,3,6,7}"
NPROC=4
PROJECT_ROOT="/data1/user/lz/wave_movie_new"
TRAINING_DIR="${PROJECT_ROOT}/Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked"
CONFIG="${PROJECT_ROOT}/configs/nz_wavefield_wavelet_resshift_xyz_4x_v3.yaml"
DATASET="${PROJECT_ROOT}/outputs/datasets/nz_wavefield_xyz_4x_eventsplit_aligned_f80_seed42"
OUTPUT_DIR="${PROJECT_ROOT}/outputs/nz_wavefield_wavelet_resshift_xyz_4x_v3_eventsplit_aligned_f80_$(date +%Y%m%d_%H%M%S)"

if [[ ! -f "${DATASET}/event_split_manifest.json" ]]; then
  echo "Aligned event-split dataset is not ready: ${DATASET}" >&2
  exit 1
fi

echo "========================================"
echo "NZ Wavefield Wavelet-ResShift V3"
echo "single-frame LR_t -> HR_t, event split, frames 3..79"
echo "========================================"
echo "Physical GPUs: ${PHYS_GPUS}"
echo "Config: ${CONFIG}"
echo "Dataset: ${DATASET}"
echo "Output: ${OUTPUT_DIR}"

mkdir -p "${OUTPUT_DIR}"
cp "${CONFIG}" "${OUTPUT_DIR}/config.yaml"
sed -i "s|log_dir:.*$|log_dir: ${OUTPUT_DIR}|g" "${OUTPUT_DIR}/config.yaml"
sed -i "s|saving_path:.*$|saving_path: ${OUTPUT_DIR}|g" "${OUTPUT_DIR}/config.yaml"

if rg -q '^  stats_ready: true$' "${OUTPUT_DIR}/config.yaml"; then
  echo "Using precomputed train-only wavelet statistics from config.yaml"
  cp "${DATASET}/wavelet_stats_train.json" "${OUTPUT_DIR}/wavelet_stats.json"
else
  python "${PROJECT_ROOT}/tools/compute_nz_wavelet_stats.py" \
    --config "${OUTPUT_DIR}/config.yaml" \
    --output "${OUTPUT_DIR}/wavelet_stats.json" \
    2>&1 | tee "${OUTPUT_DIR}/wavelet_stats.log"
fi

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

echo "Training complete; evaluating held-out test events..."
cd "${PROJECT_ROOT}"
python tools/evaluate_nz_wavelet_resshift.py \
  --run "${OUTPUT_DIR}" \
  --checkpoint best_model.pth \
  --num-samples 500 \
  --output physical_metrics_test500.json \
  2>&1 | tee "${OUTPUT_DIR}/test_inference.log"

python tools/viz_nz_wavelet_resshift_multiframe.py \
  --run "${OUTPUT_DIR}" \
  --checkpoint best_model.pth \
  --case S1.HNCZ \
  --frames 3,10,25,40,55,70,79 \
  --device 0 \
  --output-dir "${OUTPUT_DIR}/plots" \
  2>&1 | tee "${OUTPUT_DIR}/test_visualization.log"

echo "Training and held-out test inference complete: ${OUTPUT_DIR}"
