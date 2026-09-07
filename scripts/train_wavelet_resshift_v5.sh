#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAINING_DIR="${PROJECT_ROOT}/wavelet_resshift"
CONFIG="${CONFIG:-${PROJECT_ROOT}/configs/nz_wavefield_wavelet_resshift_xyz_4x_v5_f5to59.yaml}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

: "${DATASET_ROOT:?Set DATASET_ROOT to the prepared f5to59 event-split dataset}"
: "${SOURCE_INFO_PATH:?Set SOURCE_INFO_PATH to the NZ source-location metadata file}"

PYTHON_BIN="$(command -v "${PYTHON_BIN}" 2>/dev/null || true)"
[[ -x "${PYTHON_BIN}" ]] || { echo "Python executable not found" >&2; exit 1; }

PHYS_GPUS="${PHYS_GPUS:-0,1}"
NPROC="${NPROC:-2}"
MASTER_PORT="${MASTER_PORT:-29531}"
RUN_NAME="nz_wavefield_wavelet_resshift_xyz_4x_v5_f5to59_$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${OUTPUT_ROOT}/${RUN_NAME}"
RUNTIME_CONFIG="${OUTPUT_DIR}/config.yaml"

if [[ ! -f "${DATASET_ROOT}/event_split_manifest.json" ]]; then
  echo "Missing event-split manifest: ${DATASET_ROOT}/event_split_manifest.json" >&2
  exit 1
fi
if [[ ! -f "${SOURCE_INFO_PATH}" ]]; then
  echo "Missing source-location metadata: ${SOURCE_INFO_PATH}" >&2
  exit 1
fi
mkdir -p "${OUTPUT_DIR}"
"${PYTHON_BIN}" - "${CONFIG}" "${RUNTIME_CONFIG}" "${DATASET_ROOT}" "${SOURCE_INFO_PATH}" "${OUTPUT_DIR}" <<'PY'
from pathlib import Path
import sys

import yaml

source_path, destination_path, dataset_root, source_info_path, output_dir = sys.argv[1:]
config = yaml.safe_load(Path(source_path).read_text(encoding="utf-8"))
config["config"] = str(Path(destination_path).resolve())
config["data"]["dataset_root"] = str(Path(dataset_root).resolve())
config["data"]["source_info_path"] = str(Path(source_info_path).resolve())
config["log"]["log_dir"] = str(Path(output_dir).resolve())
config["train"]["saving_path"] = str(Path(output_dir).resolve())
Path(destination_path).write_text(
    yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
    encoding="utf-8",
)
PY

echo "NZ Wavefield Wavelet-ResShift V5"
echo "GPUs: ${PHYS_GPUS} (processes: ${NPROC})"
echo "Config: ${RUNTIME_CONFIG}"
echo "Dataset: ${DATASET_ROOT}"
echo "Source metadata: ${SOURCE_INFO_PATH}"
echo "Output: ${OUTPUT_DIR}"

export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_NCCL_BLOCKING_WAIT="${TORCH_NCCL_BLOCKING_WAIT:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export CUDA_VISIBLE_DEVICES="${PHYS_GPUS}"

"${PYTHON_BIN}" -m torch.distributed.run --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" \
  "${TRAINING_DIR}/main_ddp.py" --config "${RUNTIME_CONFIG}" \
  2>&1 | tee "${OUTPUT_DIR}/training.log"

"${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/evaluate_nz_wavelet_resshift.py" \
  --run "${OUTPUT_DIR}" \
  --checkpoint best_model.pth \
  --num-samples 500 \
  --output physical_metrics_test500.json \
  2>&1 | tee "${OUTPUT_DIR}/test_inference.log"

echo "Training and held-out evaluation completed: ${OUTPUT_DIR}"
