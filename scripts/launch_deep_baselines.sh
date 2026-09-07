#!/usr/bin/env bash
# Launch the retained EDSR, MWCNN, and SwinIR baselines in detached tmux panes.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION="${SESSION:-deep_sr_baselines}"
EPOCHS="${EPOCHS:-400}"
NUM_WORKERS="${NUM_WORKERS:-4}"
GPU_LIST="${GPU_LIST:-1,2,3}"
IFS=',' read -r -a GPUS <<< "${GPU_LIST}"
MODELS=(edsr mwcnn swinir)

if [[ "${#GPUS[@]}" -ne "${#MODELS[@]}" ]]; then
  echo "GPU_LIST must contain ${#MODELS[@]} comma-separated GPU ids (got ${#GPUS[@]}): ${GPU_LIST}" >&2
  exit 1
fi

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "tmux session already exists: ${SESSION}" >&2
  tmux list-panes -t "${SESSION}" -F '#{window_index}.#{pane_index} #{pane_current_command}'
  exit 1
fi

for index in "${!MODELS[@]}"; do
  model="${MODELS[$index]}"
  gpu="${GPUS[$index]}"
  command="cd '${PROJECT_ROOT}' && EPOCHS='${EPOCHS}' NUM_WORKERS='${NUM_WORKERS}' bash scripts/run_deep_baseline.sh '${model}' '${gpu}' '${EPOCHS}'"
  if [[ "${index}" -eq 0 ]]; then
    tmux new-session -d -s "${SESSION}" -n "${model}" "${command}"
  else
    tmux new-window -t "${SESSION}" -n "${model}" "${command}"
  fi
done

echo "Started tmux session: ${SESSION}"
echo "Attach: tmux attach -t ${SESSION}"
tmux list-windows -t "${SESSION}" -F '#{window_index}:#{window_name}'
