#!/usr/bin/env bash
# Wait for every GPU in a set to become available, then run one variant.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VARIANT="${1:?usage: run_ablation_when_gpu_free.sh <variant> <gpus> [epochs]}"
GPU_SET="${2:?usage: run_ablation_when_gpu_free.sh <variant> <gpus> [epochs]}"
EPOCHS="${3:-410}"
GPU_MEMORY_LIMIT_MB="${GPU_MEMORY_LIMIT_MB:-1024}"
GPU_POLL_SECONDS="${GPU_POLL_SECONDS:-60}"
CLAIM_POLL_SECONDS="${CLAIM_POLL_SECONDS:-15}"
ALLOW_BUSY_GPUS="${ALLOW_BUSY_GPUS:-0}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs/ablation}"
ABLATION_RUNNER="${ABLATION_RUNNER:-${PROJECT_ROOT}/scripts/run_ablation.sh}"
CLAIM_ROOT="${OUTPUT_ROOT}/.variant_claims"
DONE_ROOT="${OUTPUT_ROOT}/.variant_done"
SHARED_GPU_MARKER="${OUTPUT_ROOT}/.allow_shared_gpu_queue"
IFS=',' read -r -a gpu_ids <<< "${GPU_SET}"

mkdir -p "${CLAIM_ROOT}" "${DONE_ROOT}"
claim_dir="${CLAIM_ROOT}/${VARIANT}"
done_file="${DONE_ROOT}/${VARIANT}"
owns_claim=0

cleanup_claim() {
  if (( owns_claim )); then
    rmdir "${claim_dir}" 2>/dev/null || true
  fi
}
trap cleanup_claim EXIT INT TERM

while true; do
  if [[ -f "${done_file}" ]]; then
    echo "[$(date --iso-8601=seconds)] ${VARIANT} already completed by another queue; skipping"
    exit 0
  fi
  if mkdir "${claim_dir}" 2>/dev/null; then
    owns_claim=1
    break
  fi
  echo "[$(date --iso-8601=seconds)] ${VARIANT} claimed by another queue; waiting"
  sleep "${CLAIM_POLL_SECONDS}"
done

while true; do
  if [[ "${ALLOW_BUSY_GPUS}" == "1" || -f "${SHARED_GPU_MARKER}" ]]; then
    echo "[$(date --iso-8601=seconds)] shared-GPU mode enabled for ${VARIANT}"
    break
  fi
  all_available=1
  for gpu_id in "${gpu_ids[@]}"; do
    used_raw="$(nvidia-smi -i "${gpu_id}" --query-gpu=memory.used --format=csv,noheader,nounits)"
    used_mb="${used_raw%%[!0-9]*}"
    if [[ -z "${used_mb}" ]] || (( used_mb > GPU_MEMORY_LIMIT_MB )); then
      echo "[$(date --iso-8601=seconds)] GPU ${gpu_id} busy (${used_raw} MiB); waiting"
      all_available=0
    fi
  done
  if (( all_available )); then
    break
  fi
  sleep "${GPU_POLL_SECONDS}"
done

echo "[$(date --iso-8601=seconds)] GPUs ${GPU_SET} available; starting ${VARIANT}"
if bash "${ABLATION_RUNNER}" "${VARIANT}" "${GPU_SET}" "${EPOCHS}"; then
  touch "${done_file}"
  echo "[$(date --iso-8601=seconds)] ${VARIANT} completed; wrote ${done_file}"
else
  status=$?
  echo "[$(date --iso-8601=seconds)] ${VARIANT} failed with status ${status}" >&2
  exit "${status}"
fi
