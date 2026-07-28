#!/bin/bash
set -euo pipefail

PHYS_GPUS="${PHYS_GPUS:-0,1,2,3}"
NPROC=4
PROJECT_ROOT="/data1/user/lz/wave_movie_new"
TRAINING_DIR="${PROJECT_ROOT}/Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked"
CONFIG="${PROJECT_ROOT}/configs/nz_wavefield_wavelet_resshift_xyz_4x_v4.yaml"
DATASET="${PROJECT_ROOT}/outputs/datasets/nz_wavefield_xyz_4x_eventsplit_aligned_offset2_f5to79_seed42"
V3_RUN_DIR="${PROJECT_ROOT}/outputs/nz_wavefield_wavelet_resshift_xyz_4x_v3_offset2_f5to79_20260727_040452"
V3_CHECKPOINT="${V3_RUN_DIR}/best_model.pth"
V3_WAVELET_STATS="${V3_RUN_DIR}/wavelet_stats.json"
SCHEDULE_SELECTION="${PCWG_SCHEDULE_SELECTION:-${PROJECT_ROOT}/outputs/pcwg_schedule_gate/schedule_selection.json}"
OUTPUT_DIR="${PROJECT_ROOT}/outputs/nz_wavefield_pcwg_resshift_xyz_4x_v4_offset2_f5to79_$(date +%Y%m%d_%H%M%S)"

if [[ ! -f "${DATASET}/event_split_manifest.json" ]]; then
  echo "Event-split offset-2 dataset is not ready: ${DATASET}" >&2
  exit 1
fi
if [[ ! -f "${V3_CHECKPOINT}" ]]; then
  echo "V3 initialization checkpoint is missing: ${V3_CHECKPOINT}" >&2
  exit 1
fi
if [[ ! -f "${V3_WAVELET_STATS}" ]]; then
  echo "V3 train-only wavelet statistics are missing: ${V3_WAVELET_STATS}" >&2
  exit 1
fi
if [[ ! -f "${SCHEDULE_SELECTION}" ]]; then
  echo "Refusing provisional V4 training: run run_nz_pcwg_schedule_gate.sh first." >&2
  echo "Missing validation-only schedule_selection.json: ${SCHEDULE_SELECTION}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"
python "${PROJECT_ROOT}/tools/generate_pcwg_schedule_configs.py" apply-selection \
  --base-config "${CONFIG}" \
  --selection "${SCHEDULE_SELECTION}" \
  --output "${OUTPUT_DIR}/config.yaml"

if rg -q '^  status: provisional$' "${OUTPUT_DIR}/config.yaml"; then
  echo "Refusing to train with a provisional diffusion schedule." >&2
  exit 1
fi
sed -i "s|log_dir:.*$|log_dir: ${OUTPUT_DIR}|g" "${OUTPUT_DIR}/config.yaml"
sed -i "s|saving_path:.*$|saving_path: ${OUTPUT_DIR}|g" "${OUTPUT_DIR}/config.yaml"
cp "${SCHEDULE_SELECTION}" "${OUTPUT_DIR}/schedule_selection.json"
cp "${V3_WAVELET_STATS}" "${OUTPUT_DIR}/wavelet_stats.json"

echo "============================================================"
echo "PCWG-ResShift V4: LR(t-2) -> HR(t), Vx/Vy/Vz, frames 5..79"
echo "Event split; full held-out test = 23 events x 75 = 1725 samples"
echo "Physical GPUs: ${PHYS_GPUS}"
echo "Output: ${OUTPUT_DIR}"
echo "============================================================"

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

echo "Training complete; evaluating all 1,725 held-out test samples."
cd "${PROJECT_ROOT}"
python tools/evaluate_nz_wavelet_resshift.py \
  --run "${OUTPUT_DIR}" \
  --checkpoint best_model.pth \
  --num-samples 1725 \
  --structure-metrics \
  --output physical_metrics_test_full1725.json \
  2>&1 | tee "${OUTPUT_DIR}/test_inference_full1725.log"

python tools/viz_nz_wavelet_resshift_multiframe.py \
  --run "${OUTPUT_DIR}" \
  --checkpoint best_model.pth \
  --case S1.HNCZ \
  --frames 5,10,20,30,40,50,60,70,79 \
  --device 0 \
  --output-dir "${OUTPUT_DIR}/plots" \
  2>&1 | tee "${OUTPUT_DIR}/test_visualization.log"

echo "V4 training and full held-out evaluation complete: ${OUTPUT_DIR}"
