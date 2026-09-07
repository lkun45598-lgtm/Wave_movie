#!/usr/bin/env bash
# Run the six paper-facing final-model ablations sequentially.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION="${SESSION:-final_ablation_6gpu_sequential_bs96_20260906}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs/final_clean_ablation_6gpu_bs96_20260906}"
EPOCHS="${EPOCHS:-410}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DATASET_ROOT="${DATASET_ROOT:-${PROJECT_ROOT}/data/nz_wavefield_xyz_4x_eventsplit_aligned_offset2_f5to59_seed42}"
GPUS="${GPUS:-1,2,3,4,5,6}"
NPROC="${NPROC:-6}"
MASTER_PORT="${MASTER_PORT:-29606}"
DRY_RUN="${DRY_RUN:-0}"

VARIANTS=(
  final_full
  final_vanilla_resshift
  final_no_aux
  final_uniform_mse
  final_no_relative_l2
  final_no_physical_l1
)

mkdir -p "${OUTPUT_ROOT}"

queue_command() {
  local command
  command="set -o pipefail; cd $(printf '%q' "${PROJECT_ROOT}")"
  for variant in "${VARIANTS[@]}"; do
    local log="${OUTPUT_ROOT}/launch_${variant}.log"
    command+=" && DATASET_ROOT=$(printf '%q' "${DATASET_ROOT}")"
    command+=" OUTPUT_ROOT=$(printf '%q' "${OUTPUT_ROOT}")"
    command+=" PYTHON_BIN=$(printf '%q' "${PYTHON_BIN}")"
    command+=" NPROC=$(printf '%q' "${NPROC}")"
    command+=" MASTER_PORT=$(printf '%q' "${MASTER_PORT}")"
    command+=" bash scripts/run_ablation_when_gpu_free.sh $(printf '%q' "${variant}") $(printf '%q' "${GPUS}") $(printf '%q' "${EPOCHS}")"
    command+=" 2>&1 | tee $(printf '%q' "${log}")"
  done
  printf '%s' "${command}"
}

echo "GPUs ${GPUS}: ${NPROC}-process DDP (${EPOCHS} epochs each)"
for variant in "${VARIANTS[@]}"; do
  echo "  ${variant}"
done

if [[ "${DRY_RUN}" == "1" ]]; then
  exit 0
fi

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "tmux session already exists: ${SESSION}" >&2
  exit 1
fi

command="$(queue_command)"
tmux new-session -d -s "${SESSION}" -n "six_gpu_queue" "${command}"

echo "tmux session: ${SESSION}"
echo "output root: ${OUTPUT_ROOT}"
echo "attach with: tmux attach -t ${SESSION}"
