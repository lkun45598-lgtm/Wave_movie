#!/usr/bin/env bash
# Train one of the original FNO/U-Net/EDM baselines with the shared OceanNPY protocol.
# Usage: run_legacy_baseline.sh <fno|unet|edm> <gpu> [epochs]
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAINING_DIR="${PROJECT_ROOT}/wavelet_resshift"
MODEL="${1:?usage: run_legacy_baseline.sh <fno|unet|edm> <gpu> [epochs]}"
GPU="${2:?usage: run_legacy_baseline.sh <fno|unet|edm> <gpu> [epochs]}"
EPOCHS="${3:-400}"

case "${MODEL,,}" in
  fno)  MODEL_KEY="FNO2d"; CONFIG_SOURCE="${PROJECT_ROOT}/configs/nz_wavefield_fno2d_xyz_4x_highmodes_f5to59.yaml" ;;
  unet) MODEL_KEY="UNet2d"; CONFIG_SOURCE="${PROJECT_ROOT}/configs/nz_wavefield_unet2d_xyz_4x_f5to59.yaml" ;;
  edm)  MODEL_KEY="EDM"; CONFIG_SOURCE="${PROJECT_ROOT}/configs/nz_wavefield_edm_xyz_4x_f5to59.yaml" ;;
  *) echo "Unknown legacy baseline: ${MODEL}; expected fno, unet, or edm" >&2; exit 1 ;;
esac

DATASET_ROOT="${DATASET_ROOT:-${PROJECT_ROOT}/data/nz_wavefield_xyz_4x_eventsplit_aligned_offset2_f5to59_seed42}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs/legacy_baselines}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
NUM_WORKERS="${NUM_WORKERS:-4}"
TRAIN_BATCHSIZE="${TRAIN_BATCHSIZE:-}"
EVAL_BATCHSIZE="${EVAL_BATCHSIZE:-}"
RUN_NAME="${MODEL,,}_$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${OUTPUT_ROOT}/${RUN_NAME}"
RUNTIME_CONFIG="${OUTPUT_DIR}/config.yaml"

[[ -f "${CONFIG_SOURCE}" ]] || { echo "Missing config: ${CONFIG_SOURCE}" >&2; exit 1; }
[[ -f "${DATASET_ROOT}/event_split_manifest.json" ]] || {
  echo "Missing dataset manifest: ${DATASET_ROOT}/event_split_manifest.json" >&2; exit 1;
}
mkdir -p "${OUTPUT_DIR}"
"${PYTHON_BIN}" - "${CONFIG_SOURCE}" "${RUNTIME_CONFIG}" "${DATASET_ROOT}" "${OUTPUT_DIR}" "${EPOCHS}" "${MODEL_KEY}" "${NUM_WORKERS}" "${TRAIN_BATCHSIZE}" "${EVAL_BATCHSIZE}" <<'PY'
from pathlib import Path
import sys
import yaml

source, destination, dataset_root, output_dir, epochs, model_key, workers, train_batch, eval_batch = sys.argv[1:]
cfg = yaml.safe_load(Path(source).read_text(encoding="utf-8"))
cfg["config"] = str(Path(destination).resolve())
cfg["model"]["name"] = model_key
cfg["data"]["dataset_root"] = str(Path(dataset_root).resolve())
cfg["data"]["num_workers"] = int(workers)
cfg["log"]["log_dir"] = str(Path(output_dir).resolve())
cfg["train"]["saving_path"] = str(Path(output_dir).resolve())
cfg["train"]["saving_name"] = Path(output_dir).name
cfg["train"]["epochs"] = int(epochs)
if train_batch:
    cfg["data"]["train_batchsize"] = int(train_batch)
if eval_batch:
    cfg["data"]["eval_batchsize"] = int(eval_batch)
Path(destination).write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
PY

echo "Legacy baseline: ${MODEL_KEY}"
echo "GPU: ${GPU} | epochs: ${EPOCHS} | workers: ${NUM_WORKERS}"
echo "Config: ${RUNTIME_CONFIG}"
echo "Output: ${OUTPUT_DIR}"

export CUDA_VISIBLE_DEVICES="${GPU}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_NCCL_BLOCKING_WAIT="${TORCH_NCCL_BLOCKING_WAIT:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

"${PYTHON_BIN}" "${TRAINING_DIR}/main.py" --config "${RUNTIME_CONFIG}" 2>&1 | tee "${OUTPUT_DIR}/training.log"
