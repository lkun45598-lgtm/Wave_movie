#!/usr/bin/env bash
set -euo pipefail

MODEL_SLUG="${1:-unet2d}"
PHYSICAL_GPU="${2:-0}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_DIR="${ROOT_DIR}/configs/bohai_xyz_2x/baselines_xyz_sparsemask2x"
TRAIN_DIR="${ROOT_DIR}/scripts/ocean-SR-training-masked"
LOG_ROOT="/data1/user/lz/wave_movie/testouts/baselines_xyz_sparsemask2x"
LAUNCH_LOG_DIR="${LOG_ROOT}/_launch_logs"

mkdir -p "${LAUNCH_LOG_DIR}"

SRC_CONFIG="${CONFIG_DIR}/bohai_xyz_sparsemask2x_${MODEL_SLUG}_200ep.yaml"
if [[ ! -f "${SRC_CONFIG}" ]]; then
  echo "No config found for model slug '${MODEL_SLUG}' in ${CONFIG_DIR}" >&2
  exit 1
fi

SESSION="bohai_${MODEL_SLUG}_gpu${PHYSICAL_GPU}"
if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "[skip] tmux session already exists: ${SESSION}"
  exit 0
fi

RUN_CONFIG="${CONFIG_DIR}/tmux_gpu${PHYSICAL_GPU}_bohai_xyz_sparsemask2x_${MODEL_SLUG}_200ep.yaml"
LAUNCH_LOG="${LAUNCH_LOG_DIR}/${MODEL_SLUG}_gpu${PHYSICAL_GPU}.log"

python - "${SRC_CONFIG}" "${RUN_CONFIG}" "${PHYSICAL_GPU}" "${MODEL_SLUG}" <<'PY'
from pathlib import Path
import sys
import yaml

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
physical_gpu = int(sys.argv[3])
model_slug = sys.argv[4]
cfg = yaml.safe_load(src.read_text(encoding="utf-8"))

# The process sees one physical GPU via CUDA_VISIBLE_DEVICES, so inside the
# process that device is always cuda:0.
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

COMMAND="cd '${TRAIN_DIR}' && \
export CUDA_VISIBLE_DEVICES='${PHYSICAL_GPU}' && \
export PYTHONUNBUFFERED=1 && \
export MPLCONFIGDIR='/tmp/matplotlib-lz' && \
conda run -n pytorch python main.py \
--config '../../configs/bohai_xyz_2x/baselines_xyz_sparsemask2x/$(basename "${RUN_CONFIG}")' \
2>&1 | tee '${LAUNCH_LOG}'"

tmux new-session -d -s "${SESSION}" "${COMMAND}"
echo "[start] ${SESSION} physical_gpu=${PHYSICAL_GPU} log=${LAUNCH_LOG}"
