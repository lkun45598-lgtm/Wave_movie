#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAIN_DIR="${ROOT_DIR}/scripts/ocean-SR-training-masked"
OUT_ROOT="/data1/user/lz/wave_movie/testouts/baselines_xyz_sparsemask2x"
LOG_DIR="${OUT_ROOT}/_launch_logs"

mkdir -p "${LOG_DIR}"

# First prediction wave: one model per GPU on physical GPUs 1-7.
# Remaining models can be launched after one of these finishes.
MODELS=(
  "unet2d:UNet2d:${OUT_ROOT}/unet2d_gpu0:1"
  "edsr:EDSR:${OUT_ROOT}/edsr_restoration_gpu1:2"
  "temporal3dunet:Temporal3DUNet:${OUT_ROOT}/temporal3dunet_gpu2:3"
  "swinir:SwinIR:${OUT_ROOT}/swinir_restoration_gpu0:4"
  "m2no2d:M2NO2d:${OUT_ROOT}/m2no2d_gpu1:5"
  "fno2d:FNO2d_modes24:${OUT_ROOT}/fno2d_modes24_gpu0:6"
  "mwt2d:MWT2d:${OUT_ROOT}/mwt2d_gpu2:7"
)

for item in "${MODELS[@]}"; do
  IFS=":" read -r slug label run_dir gpu <<<"${item}"
  config="${run_dir}/config.yaml"
  pred_dir="${run_dir}/predictions"
  session="bohai_predict_${slug}_gpu${gpu}"
  launch_log="${LOG_DIR}/predict_${slug}_gpu${gpu}.log"

  if [[ ! -f "${config}" ]]; then
    echo "[skip] ${label}: missing config ${config}" >&2
    continue
  fi

  if tmux has-session -t "${session}" 2>/dev/null; then
    echo "[skip] ${session} already exists"
    continue
  fi

  if [[ -d "${pred_dir}" ]]; then
    count="$(find "${pred_dir}" -maxdepth 1 -type f -name '*_sr.npy' | wc -l | tr -d ' ')"
    if [[ "${count}" -ge 7200 ]]; then
      echo "[skip] ${label}: predictions already complete (${count})"
      continue
    fi
  fi

  command="cd '${TRAIN_DIR}' && \
export CUDA_VISIBLE_DEVICES='${gpu}' && \
export PYTHONUNBUFFERED=1 && \
export MPLCONFIGDIR='/tmp/matplotlib-lz' && \
echo '==== [predict start] ${label} gpu=${gpu} run_dir=${run_dir} ====' && \
conda run -n pytorch python main.py --mode predict --config '${config}' && \
echo '==== [predict done] ${label} count='\"\$(find '${pred_dir}' -maxdepth 1 -type f -name '*_sr.npy' | wc -l | tr -d ' ')\"' ====' \
2>&1 | tee -a '${launch_log}'"

  tmux new-session -d -s "${session}" "${command}"
  echo "[start] ${session} log=${launch_log}"
done
