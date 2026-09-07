#!/usr/bin/env bash
# Launch the original FNO, U-Net, and EDM baselines in detached tmux windows.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION="${SESSION:-legacy_sr_baselines}"
EPOCHS="${EPOCHS:-400}"
NUM_WORKERS="${NUM_WORKERS:-4}"
GPU_LIST="${GPU_LIST:-3,4,2}"
IFS=',' read -r -a GPUS <<< "${GPU_LIST}"
MODELS=(fno unet edm)

if [[ "${#GPUS[@]}" -ne "${#MODELS[@]}" ]]; then
  echo "GPU_LIST must contain ${#MODELS[@]} ids (got ${#GPUS[@]}): ${GPU_LIST}" >&2
  exit 1
fi
if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "tmux session already exists: ${SESSION}" >&2
  tmux list-windows -t "${SESSION}" -F '#{window_index}:#{window_name} #{pane_current_command}'
  exit 1
fi

for index in "${!MODELS[@]}"; do
  model="${MODELS[$index]}"
  gpu="${GPUS[$index]}"
  command="cd '${PROJECT_ROOT}' && EPOCHS='${EPOCHS}' NUM_WORKERS='${NUM_WORKERS}' bash scripts/run_legacy_baseline.sh '${model}' '${gpu}' '${EPOCHS}'"
  if [[ "${index}" -eq 0 ]]; then
    tmux new-session -d -s "${SESSION}" -n "${model}" "${command}"
  else
    tmux new-window -t "${SESSION}" -n "${model}" "${command}"
  fi
done

echo "Started tmux session: ${SESSION}"
echo "Attach: tmux attach -t ${SESSION}"
tmux list-windows -t "${SESSION}" -F '#{window_index}:#{window_name}'
