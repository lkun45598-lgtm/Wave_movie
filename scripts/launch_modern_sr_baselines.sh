#!/usr/bin/env bash
# Launch the modern HAT and DRCT-style baselines in detached tmux windows.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION="${SESSION:-modern_sr_baselines}"
EPOCHS="${EPOCHS:-400}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MODELS=(hat drct)
HAT_GPUS="${HAT_GPUS:-0,1}"
DRCT_GPUS="${DRCT_GPUS:-2,3}"
HAT_BATCH_SIZE="${HAT_BATCH_SIZE:-8}"
DRCT_BATCH_SIZE="${DRCT_BATCH_SIZE:-16}"
if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "tmux session already exists: ${SESSION}" >&2
  tmux list-windows -t "${SESSION}" -F '#{window_index}:#{window_name} #{pane_current_command}'
  exit 1
fi

GPU_GROUPS=("${HAT_GPUS}" "${DRCT_GPUS}")
BATCH_SIZES=("${HAT_BATCH_SIZE}" "${DRCT_BATCH_SIZE}")
PORTS=("${HAT_MASTER_PORT:-29620}" "${DRCT_MASTER_PORT:-29621}")

for index in "${!MODELS[@]}"; do
  model="${MODELS[$index]}"
  gpu="${GPU_GROUPS[$index]}"
  IFS=',' read -r -a model_gpus <<< "${gpu}"
  nproc="${#model_gpus[@]}"
  command="cd '${PROJECT_ROOT}' && EPOCHS='${EPOCHS}' NUM_WORKERS='${NUM_WORKERS}' NPROC='${nproc}' MASTER_PORT='${PORTS[$index]}' TRAIN_BATCHSIZE='${BATCH_SIZES[$index]}' bash scripts/run_deep_baseline.sh '${model}' '${gpu}' '${EPOCHS}'"
  if [[ "${index}" -eq 0 ]]; then
    tmux new-session -d -s "${SESSION}" -n "${model}" "${command}"
  else
    tmux new-window -t "${SESSION}" -n "${model}" "${command}"
  fi
done

echo "Started tmux session: ${SESSION}"
tmux list-windows -t "${SESSION}" -F '#{window_index}:#{window_name}'
