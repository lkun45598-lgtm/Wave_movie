#!/usr/bin/env bash
# Launch one Wavelet-ResShift ablation variant on the NZ 4x wavefield task.
#
# Usage:
#   bash scripts/run_ablation.sh <variant> <gpus> [epochs]
#   bash scripts/run_ablation.sh b1_no_aux 2 3     # 3-epoch smoke run on GPU 2
#   bash scripts/run_ablation.sh nw_spatial 0,1,2,3   # full 400-epoch run
#
# Env overrides (defaults match the frozen V5 run):
#   DATASET_ROOT     NZ event-split dataset directory
#   SOURCE_INFO_PATH NZ source-location metadata file
#   OUTPUT_ROOT      parent directory for run outputs (default: PROJECT_ROOT/outputs/ablation)
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAINING_DIR="${PROJECT_ROOT}/wavelet_resshift"
PYTHON_BIN="${PYTHON_BIN:-python3}"

PYTHON_BIN="$(command -v "${PYTHON_BIN}" 2>/dev/null || true)"
[[ -x "${PYTHON_BIN}" ]] || { echo "Python executable not found" >&2; exit 1; }

VARIANT="${1:?usage: run_ablation.sh <variant> <gpus> [epochs]}"
GPUS="${2:?usage: run_ablation.sh <variant> <gpus> [epochs]}"
EPOCHS="${3:-400}"

CONFIG="${PROJECT_ROOT}/configs/ablation/${VARIANT}.yaml"
[[ -f "${CONFIG}" ]] || { echo "no such variant config: ${CONFIG}" >&2; exit 1; }

: "${DATASET_ROOT:?Set DATASET_ROOT to the prepared f5to59 event-split dataset}"
: "${SOURCE_INFO_PATH:?Set SOURCE_INFO_PATH to the NZ source-location metadata file}"

OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs/ablation}"
NPROC="${NPROC:-1}"
MASTER_PORT="${MASTER_PORT:-29550}"
RUN_NAME="${VARIANT}_$(date +%Y%m%d_%H%M%S)"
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
"${PYTHON_BIN}" - "${CONFIG}" "${RUNTIME_CONFIG}" "${DATASET_ROOT}" "${SOURCE_INFO_PATH}" "${OUTPUT_DIR}" "${EPOCHS}" <<'PY'
from pathlib import Path
import sys

import yaml

source_path, destination_path, dataset_root, source_info_path, output_dir, epochs = sys.argv[1:]
config = yaml.safe_load(Path(source_path).read_text(encoding="utf-8"))
config["config"] = str(Path(destination_path).resolve())
config["data"]["dataset_root"] = str(Path(dataset_root).resolve())
config["data"]["source_info_path"] = str(Path(source_info_path).resolve())
config["log"]["log_dir"] = str(Path(output_dir).resolve())
config["train"]["saving_path"] = str(Path(output_dir).resolve())
config["train"]["epochs"] = int(epochs)
Path(destination_path).write_text(
    yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
    encoding="utf-8",
)
PY

echo "Ablation variant: ${VARIANT}"
echo "GPUs: ${GPUS} (processes: ${NPROC}) | epochs: ${EPOCHS}"
echo "Config: ${RUNTIME_CONFIG}"
echo "Dataset: ${DATASET_ROOT}"
echo "Output: ${OUTPUT_DIR}"

export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_NCCL_BLOCKING_WAIT="${TORCH_NCCL_BLOCKING_WAIT:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export CUDA_VISIBLE_DEVICES="${GPUS}"

if [[ "${NPROC}" -gt 1 ]]; then
  "${PYTHON_BIN}" -m torch.distributed.run --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" \
    "${TRAINING_DIR}/main_ddp.py" --config "${RUNTIME_CONFIG}" \
    2>&1 | tee "${OUTPUT_DIR}/training.log"
else
  "${PYTHON_BIN}" "${TRAINING_DIR}/main.py" --config "${RUNTIME_CONFIG}" \
    2>&1 | tee "${OUTPUT_DIR}/training.log"
fi

echo "Ablation training finished: ${OUTPUT_DIR}"
