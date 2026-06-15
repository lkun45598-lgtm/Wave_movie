#!/usr/bin/env bash
set -euo pipefail

PHYSICAL_GPU="${1:-1}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAIN_DIR="${ROOT_DIR}/scripts/ocean-SR-training-masked"
OUT_ROOT="/data1/user/lz/wave_movie/testouts/baselines_xyz_sparsemask2x"
QUEUE_LOG="${OUT_ROOT}/_launch_logs/predict_queue_gpu${PHYSICAL_GPU}.log"
SESSION="bohai_predict_xyz_gpu${PHYSICAL_GPU}"

mkdir -p "${OUT_ROOT}/_launch_logs"

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "[skip] tmux session already exists: ${SESSION}"
  exit 0
fi

read -r -d '' COMMAND <<EOF || true
set -euo pipefail
cd '${TRAIN_DIR}'
export CUDA_VISIBLE_DEVICES='${PHYSICAL_GPU}'
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR='/tmp/matplotlib-lz'

run_predict() {
  local name="\$1"
  local run_dir="\$2"
  local config="\${run_dir}/config.yaml"
  local pred_dir="\${run_dir}/predictions"
  echo "==== [\$(date '+%F %T')] predict \${name} ===="
  if [[ ! -f "\${config}" ]]; then
    echo "[error] missing config: \${config}" >&2
    return 1
  fi
  if [[ -d "\${pred_dir}" ]]; then
    local count
    count="\$(find "\${pred_dir}" -maxdepth 1 -type f -name '*_sr.npy' | wc -l | tr -d ' ')"
    if [[ "\${count}" -ge 7200 ]]; then
      echo "[skip] \${name}: predictions already complete (\${count})"
      return 0
    fi
    echo "[resume] \${name}: existing prediction count=\${count}, rerunning predict"
  fi
  conda run -n pytorch python main.py --mode predict --config "\${config}"
  local final_count
  final_count="\$(find "\${pred_dir}" -maxdepth 1 -type f -name '*_sr.npy' | wc -l | tr -d ' ')"
  echo "==== [\$(date '+%F %T')] done \${name}: predictions=\${final_count} ===="
}

run_predict "UNet2d"              "${OUT_ROOT}/unet2d_gpu0"
run_predict "EDSR"                "${OUT_ROOT}/edsr_restoration_gpu1"
run_predict "Temporal3DUNet"      "${OUT_ROOT}/temporal3dunet_gpu2"
run_predict "SwinIR"              "${OUT_ROOT}/swinir_restoration_gpu0"
run_predict "M2NO2d"              "${OUT_ROOT}/m2no2d_gpu1"
run_predict "FNO2d modes24"       "${OUT_ROOT}/fno2d_modes24_gpu0"
run_predict "MWT2d"               "${OUT_ROOT}/mwt2d_gpu2"
run_predict "Swin Transformer"    "${OUT_ROOT}/swin_transformer_gpu3"
run_predict "Galerkin Transformer" "${OUT_ROOT}/galerkin_transformer_gpu4"

echo "==== [\$(date '+%F %T')] all baseline predictions finished ===="
EOF

tmux new-session -d -s "${SESSION}" "${COMMAND} 2>&1 | tee -a '${QUEUE_LOG}'"
echo "[start] ${SESSION} physical_gpu=${PHYSICAL_GPU} log=${QUEUE_LOG}"
