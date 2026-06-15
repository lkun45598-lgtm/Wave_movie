#!/usr/bin/env bash
set -euo pipefail

# Staggered full prediction launcher for Bohai XYZ SparseMask2x baselines.
#
# Why this exists:
#   Launching all predict jobs at the exact same time can make every process
#   build/load the full test set concurrently, which is easy to mistake for a
#   hang and can overload storage. This launcher starts one model, gives it a
#   short warm-up window, then launches the next model.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAIN_DIR="${ROOT_DIR}/scripts/ocean-SR-training-masked"
OUT_ROOT="/data1/user/lz/wave_movie/testouts/baselines_xyz_sparsemask2x"
LOG_DIR="${OUT_ROOT}/_launch_logs"

mkdir -p "${LOG_DIR}"

IFS="," read -r -a GPUS <<<"${1:-1,2,3,4,5,6,7}"
READY_TIMEOUT_SECONDS="${READY_TIMEOUT_SECONDS:-120}"
POLL_SECONDS="${POLL_SECONDS:-30}"
EXPECTED_PREDICTIONS="${EXPECTED_PREDICTIONS:-7200}"

MODELS=(
  "m2no2d:M2NO2d:${OUT_ROOT}/m2no2d_gpu1"
  "swinir:SwinIR:${OUT_ROOT}/swinir_restoration_gpu0"
  "edsr:EDSR:${OUT_ROOT}/edsr_restoration_gpu1"
  "temporal3dunet:Temporal3DUNet:${OUT_ROOT}/temporal3dunet_gpu2"
  "unet2d:UNet2d:${OUT_ROOT}/unet2d_gpu0"
  "fno2d:FNO2d_modes24:${OUT_ROOT}/fno2d_modes24_gpu0"
  "mwt2d:MWT2d:${OUT_ROOT}/mwt2d_gpu2"
  "swin_transformer:Swin_Transformer:${OUT_ROOT}/swin_transformer_gpu3"
  "galerkin_transformer:Galerkin_Transformer:${OUT_ROOT}/galerkin_transformer_gpu4"
)

declare -A GPU_SESSION=()

count_predictions() {
  local pred_dir="$1"
  if [[ -d "${pred_dir}" ]]; then
    find "${pred_dir}" -maxdepth 1 -type f -name '*_sr.npy' | wc -l | tr -d ' '
  else
    echo 0
  fi
}

session_alive() {
  local session="$1"
  tmux has-session -t "${session}" 2>/dev/null
}

wait_for_gpu_slot() {
  while true; do
    for gpu in "${GPUS[@]}"; do
      local session="${GPU_SESSION[${gpu}]:-}"
      if [[ -z "${session}" ]] || ! session_alive "${session}"; then
        echo "${gpu}"
        return 0
      fi
    done
    echo "[$(date '+%F %T')] all launcher GPU slots are busy; waiting ${POLL_SECONDS}s..." >&2
    sleep "${POLL_SECONDS}"
  done
}

wait_for_ready() {
  local label="$1"
  local session="$2"
  local launch_log="$3"
  local pred_dir="$4"
  local before_count="$5"
  local start_ts
  start_ts="$(date +%s)"

  while true; do
    local now elapsed current_count
    now="$(date +%s)"
    elapsed=$((now - start_ts))
    current_count="$(count_predictions "${pred_dir}")"

    if [[ "${current_count}" -gt "${before_count}" ]]; then
      echo "[$(date '+%F %T')] ${label} is writing predictions: ${before_count} -> ${current_count}"
      return 0
    fi

    if [[ -f "${launch_log}" ]] && grep -q "predict_start" "${launch_log}"; then
      echo "[$(date '+%F %T')] ${label} reached predict_start; launching next job."
      return 0
    fi

    if ! session_alive "${session}"; then
      echo "[$(date '+%F %T')] ${label} session exited before writing predictions; check ${launch_log}" >&2
      return 1
    fi

    if [[ "${elapsed}" -ge "${READY_TIMEOUT_SECONDS}" ]]; then
      echo "[$(date '+%F %T')] ${label} still initializing after ${READY_TIMEOUT_SECONDS}s; proceeding with staggered launch anyway."
      return 0
    fi

    sleep "${POLL_SECONDS}"
  done
}

launch_predict() {
  local slug="$1"
  local label="$2"
  local run_dir="$3"
  local gpu="$4"
  local config="${run_dir}/config.yaml"
  local pred_dir="${run_dir}/predictions"
  local session="bohai_predict_${slug}_gpu${gpu}"
  local launch_log="${LOG_DIR}/predict_${slug}_gpu${gpu}_staggered.log"
  local before_count

  if [[ ! -f "${config}" ]]; then
    echo "[skip] ${label}: missing config ${config}" >&2
    return 0
  fi

  before_count="$(count_predictions "${pred_dir}")"
  if [[ "${before_count}" -ge "${EXPECTED_PREDICTIONS}" ]]; then
    echo "[skip] ${label}: predictions already complete (${before_count})"
    return 0
  fi

  if session_alive "${session}"; then
    echo "[skip] ${session} already exists"
    GPU_SESSION["${gpu}"]="${session}"
    return 0
  fi

  mkdir -p "${pred_dir}"
  : > "${launch_log}"

  local command
  command="set -euo pipefail
cd '${TRAIN_DIR}'
export CUDA_VISIBLE_DEVICES='${gpu}'
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR='/tmp/matplotlib-lz'
echo '==== ['\"\$(date '+%F %T')\"'] predict start ${label} gpu=${gpu} run_dir=${run_dir} ===='
conda run -n pytorch python main.py --mode predict --config '${config}'
final_count=\"\$(find '${pred_dir}' -maxdepth 1 -type f -name '*_sr.npy' | wc -l | tr -d ' ')\"
echo '==== ['\"\$(date '+%F %T')\"'] predict done ${label} predictions='\"\${final_count}\"' ===='
"

  tmux new-session -d -s "${session}" "${command} 2>&1 | tee -a '${launch_log}'"
  GPU_SESSION["${gpu}"]="${session}"
  echo "[start] ${session} label=${label} gpu=${gpu} before_predictions=${before_count} log=${launch_log}"
  if ! wait_for_ready "${label}" "${session}" "${launch_log}" "${pred_dir}" "${before_count}"; then
    echo "[warn] ${label} did not reach ready state; continuing with remaining models." >&2
  fi
}

echo "==== [$(date '+%F %T')] staggered predict launcher start ===="
echo "GPUs: ${GPUS[*]}"
echo "ready_timeout=${READY_TIMEOUT_SECONDS}s poll=${POLL_SECONDS}s expected_predictions=${EXPECTED_PREDICTIONS}"

for item in "${MODELS[@]}"; do
  IFS=":" read -r slug label run_dir <<<"${item}"
  gpu="$(wait_for_gpu_slot)"
  launch_predict "${slug}" "${label}" "${run_dir}" "${gpu}"
done

echo "==== [$(date '+%F %T')] all predict jobs have been launched ===="
for gpu in "${GPUS[@]}"; do
  session="${GPU_SESSION[${gpu}]:-}"
  if [[ -n "${session}" ]]; then
    echo "gpu=${gpu} session=${session}"
  fi
done
