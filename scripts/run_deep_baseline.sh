#!/usr/bin/env bash
# Train one supervised deep-learning baseline with the shared OceanNPY protocol.
# Usage: run_deep_baseline.sh <model> <gpu[,gpu...]> [epochs]
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAINING_DIR="${PROJECT_ROOT}/wavelet_resshift"
MODEL="${1:?usage: run_deep_baseline.sh <model> <gpu> [epochs]}"
GPU="${2:?usage: run_deep_baseline.sh <model> <gpu[,gpu...]> [epochs]}"
EPOCHS="${3:-400}"
CONFIG="${PROJECT_ROOT}/configs/baselines/${MODEL,,}.yaml"
[[ -f "${CONFIG}" ]] || { echo "Missing baseline config: ${CONFIG}" >&2; exit 1; }

DATASET_ROOT="${DATASET_ROOT:-${PROJECT_ROOT}/data/nz_wavefield_xyz_4x_eventsplit_aligned_offset2_f5to59_seed42}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs/baselines}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCHRUN_BIN="${TORCHRUN_BIN:-torchrun}"
NUM_WORKERS="${NUM_WORKERS:-4}"
IFS=',' read -r -a GPU_IDS <<< "${GPU}"
NPROC="${NPROC:-${#GPU_IDS[@]}}"
MASTER_PORT="${MASTER_PORT:-29610}"
RUN_NAME="${MODEL,,}_$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${OUTPUT_ROOT}/${RUN_NAME}"
RUNTIME_CONFIG="${OUTPUT_DIR}/config.yaml"

[[ -f "${DATASET_ROOT}/event_split_manifest.json" ]] || {
  echo "Missing dataset manifest: ${DATASET_ROOT}/event_split_manifest.json" >&2; exit 1;
}
mkdir -p "${OUTPUT_DIR}"
"${PYTHON_BIN}" - "${CONFIG}" "${RUNTIME_CONFIG}" "${DATASET_ROOT}" "${OUTPUT_DIR}" "${EPOCHS}" <<'PY'
from pathlib import Path
import os
import sys
import yaml

source, destination, dataset_root, output_dir, epochs = sys.argv[1:]
cfg = yaml.safe_load(Path(source).read_text(encoding="utf-8"))
cfg["config"] = str(Path(destination).resolve())
cfg["data"]["dataset_root"] = str(Path(dataset_root).resolve())
cfg["log"]["log_dir"] = str(Path(output_dir).resolve())
cfg["train"]["saving_path"] = str(Path(output_dir).resolve())
cfg["train"]["saving_name"] = Path(output_dir).name
cfg["train"]["epochs"] = int(epochs)
gpu_list = [part.strip() for part in os.environ.get("GPU_LIST", "").split(",") if part.strip()]
nproc = int(os.environ.get("NPROC", str(len(gpu_list) or 1)))
cfg["train"]["distribute"] = nproc > 1
cfg["train"]["distribute_mode"] = "DDP"
cfg["train"]["device_ids"] = list(range(nproc))
cfg["train"]["device"] = 0
if os.environ.get("TRAIN_BATCHSIZE"):
    cfg["data"]["train_batchsize"] = int(os.environ["TRAIN_BATCHSIZE"])
if os.environ.get("EVAL_BATCHSIZE"):
    cfg["data"]["eval_batchsize"] = int(os.environ["EVAL_BATCHSIZE"])
cfg["data"]["num_workers"] = int(os.environ.get("NUM_WORKERS", cfg["data"].get("num_workers", 4)))
Path(destination).write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
PY

echo "Baseline: ${MODEL}"
echo "GPU: ${GPU} | processes: ${NPROC} | epochs: ${EPOCHS}"
echo "Config: ${RUNTIME_CONFIG}"
echo "Output: ${OUTPUT_DIR}"

export GPU_LIST="${GPU}"
export CUDA_VISIBLE_DEVICES="${GPU}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_NCCL_BLOCKING_WAIT="${TORCH_NCCL_BLOCKING_WAIT:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

if [[ "${NPROC}" -gt 1 ]]; then
  "${TORCHRUN_BIN}" --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" \
    "${TRAINING_DIR}/main_ddp.py" --config "${RUNTIME_CONFIG}" 2>&1 | tee "${OUTPUT_DIR}/training.log"
else
  "${PYTHON_BIN}" "${TRAINING_DIR}/main.py" --config "${RUNTIME_CONFIG}" 2>&1 | tee "${OUTPUT_DIR}/training.log"
fi
