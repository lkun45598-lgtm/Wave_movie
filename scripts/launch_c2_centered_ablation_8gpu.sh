#!/usr/bin/env bash
# Run six C2-centered ablations in two concurrent four-GPU queues.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION="${SESSION:-c2_centered_ablation_8gpu_20260907}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs/c2_centered_ablation_8gpu_20260907}"
EPOCHS="${EPOCHS:-400}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
: "${DATASET_ROOT:?Set DATASET_ROOT to the prepared f5to59 event-split dataset}"
: "${SOURCE_INFO_PATH:?Set SOURCE_INFO_PATH to the NZ source-location metadata file}"
LANE0_GPUS="${LANE0_GPUS:-0,1,2,3}"
LANE1_GPUS="${LANE1_GPUS:-4,5,6,7}"
NPROC="${NPROC:-4}"
LANE0_PORT="${LANE0_PORT:-29710}"
LANE1_PORT="${LANE1_PORT:-29711}"
DRY_RUN="${DRY_RUN:-0}"

LANE0_VARIANTS=(nw_spatial nw_no_source_geometry nw_uniform_wavelet_loss)
LANE1_VARIANTS=(nw_no_aux nw_no_structure_losses nw_no_physical_l1)

mkdir -p "${OUTPUT_ROOT}"

PYTHON_BIN="$(command -v "${PYTHON_BIN}" 2>/dev/null || true)"
[[ -x "${PYTHON_BIN}" ]] || {
  echo "Python executable not found" >&2
  exit 1
}

build_lane_command() {
  local gpus="$1"
  local port="$2"
  shift 2
  local variants=("$@")
  local command="set -o pipefail; cd $(printf '%q' "${PROJECT_ROOT}")"

  for variant in "${variants[@]}"; do
    local log="${OUTPUT_ROOT}/launch_${variant}.log"
    command+=" && DATASET_ROOT=$(printf '%q' "${DATASET_ROOT}")"
    command+=" SOURCE_INFO_PATH=$(printf '%q' "${SOURCE_INFO_PATH}")"
    command+=" OUTPUT_ROOT=$(printf '%q' "${OUTPUT_ROOT}")"
    command+=" PYTHON_BIN=$(printf '%q' "${PYTHON_BIN}")"
    command+=" NPROC=$(printf '%q' "${NPROC}")"
    command+=" MASTER_PORT=$(printf '%q' "${port}")"
    command+=" WAVELET_DDP_TIMEOUT_MINUTES=30"
    command+=" bash scripts/run_ablation.sh $(printf '%q' "${variant}") $(printf '%q' "${gpus}") $(printf '%q' "${EPOCHS}")"
    command+=" 2>&1 | tee $(printf '%q' "${log}")"
  done
  printf '%s' "${command}"
}

lane0_command="$(build_lane_command "${LANE0_GPUS}" "${LANE0_PORT}" "${LANE0_VARIANTS[@]}")"
lane1_command="$(build_lane_command "${LANE1_GPUS}" "${LANE1_PORT}" "${LANE1_VARIANTS[@]}")"

echo "lane0 GPUs ${LANE0_GPUS} (port ${LANE0_PORT}): ${LANE0_VARIANTS[*]}"
echo "lane1 GPUs ${LANE1_GPUS} (port ${LANE1_PORT}): ${LANE1_VARIANTS[*]}"
echo "DDP ranks per lane: ${NPROC}; epochs per variant: ${EPOCHS}"
echo "output root: ${OUTPUT_ROOT}"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "DRY RUN: tmux session was not created"
  exit 0
fi

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "tmux session already exists: ${SESSION}" >&2
  exit 1
fi

tmux new-session -d -s "${SESSION}" -n lane0 "${lane0_command}"
tmux new-window -t "${SESSION}" -n lane1 "${lane1_command}"

echo "tmux session: ${SESSION}"
echo "attach with: tmux attach -t ${SESSION}"
