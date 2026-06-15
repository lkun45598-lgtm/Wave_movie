#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_DIR="${ROOT_DIR}/configs/bohai_xyz_2x/baselines_xyz_sparsemask2x"
TRAIN_DIR="${ROOT_DIR}/scripts/ocean-SR-training-masked"
LOG_ROOT="/data1/user/lz/wave_movie/testouts/baselines_xyz_sparsemask2x"
LAUNCH_LOG_DIR="${LOG_ROOT}/_launch_logs"

mkdir -p "${LAUNCH_LOG_DIR}"

MODELS=(
  "unet2d"
  "temporal3dunet"
  "edsr_restoration"
  "swinir_restoration"
  "fno2d_modes24"
  "m2no2d"
  "mwt2d"
  "swin_transformer"
)

GPUS=(0 1 2 3 4 5 6 7)

for idx in "${!MODELS[@]}"; do
  model_slug="${MODELS[$idx]}"
  physical_gpu="${GPUS[$idx]}"
  session="bohai_${model_slug}_gpu${physical_gpu}"
  src_config="${CONFIG_DIR}/bohai_xyz_sparsemask2x_${model_slug}_200ep.yaml"

  if [[ ! -f "${src_config}" ]]; then
    echo "[skip] no config for ${model_slug}" >&2
    continue
  fi

  if tmux has-session -t "${session}" 2>/dev/null; then
    echo "[skip] tmux session already exists: ${session}"
    continue
  fi

  run_config="${CONFIG_DIR}/tmux_gpu${physical_gpu}_$(basename "${src_config}")"
  launch_log="${LAUNCH_LOG_DIR}/${model_slug}_gpu${physical_gpu}.log"

  python - "${src_config}" "${run_config}" "${physical_gpu}" "${model_slug}" <<'PY'
from pathlib import Path
import sys
import yaml

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
physical_gpu = int(sys.argv[3])
model_slug = sys.argv[4]
cfg = yaml.safe_load(src.read_text(encoding="utf-8"))

# Each tmux process exposes exactly one physical GPU. Inside the process that
# GPU is cuda:0, regardless of the original physical id.
cfg["train"]["device"] = 0
cfg["train"]["device_ids"] = [0]
cfg["train"]["distribute"] = False
cfg["train"]["distribute_mode"] = "DP"
cfg["log"]["log_dir"] = (
    f"/data1/user/lz/wave_movie/testouts/baselines_xyz_sparsemask2x/"
    f"{model_slug}_gpu{physical_gpu}"
)
cfg["log"]["wandb"] = False
dst.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
print(dst)
PY

  command="cd '${TRAIN_DIR}' && \
export CUDA_VISIBLE_DEVICES='${physical_gpu}' && \
export PYTHONUNBUFFERED=1 && \
export MPLCONFIGDIR='/tmp/matplotlib-lz' && \
conda run -n pytorch python main.py \
--config '../../configs/bohai_xyz_2x/baselines_xyz_sparsemask2x/$(basename "${run_config}")' \
2>&1 | tee '${launch_log}'"

  tmux new-session -d -s "${session}" "${command}"
  echo "[start] ${session} physical_gpu=${physical_gpu} log=${launch_log}"
done
