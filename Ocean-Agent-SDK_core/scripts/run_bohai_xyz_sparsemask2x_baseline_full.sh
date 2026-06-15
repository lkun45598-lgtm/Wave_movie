#!/usr/bin/env bash
set -euo pipefail

MODEL_SLUG="${1:-unet2d}"
GPU_ID="${2:-0}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_DIR="${ROOT_DIR}/configs/bohai_xyz_2x/baselines_xyz_sparsemask2x"
TRAIN_DIR="${ROOT_DIR}/scripts/ocean-SR-training-masked"
SRC_CONFIG="${CONFIG_DIR}/bohai_xyz_sparsemask2x_${MODEL_SLUG}_200ep.yaml"

if [[ ! -f "${SRC_CONFIG}" ]]; then
  echo "No config found for model slug '${MODEL_SLUG}' in ${CONFIG_DIR}" >&2
  exit 1
fi

RUN_CONFIG="${CONFIG_DIR}/gpu${GPU_ID}_$(basename "${SRC_CONFIG}")"

python - "${SRC_CONFIG}" "${RUN_CONFIG}" "${GPU_ID}" <<'PY'
from pathlib import Path
import sys
import yaml

src, dst, gpu = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
slug = src.stem.replace("bohai_xyz_sparsemask2x_", "").replace("_200ep", "")
cfg["train"]["device"] = gpu
cfg["train"]["device_ids"] = [gpu]
cfg["log"]["log_dir"] = f"/data1/user/lz/wave_movie/testouts/baselines_xyz_sparsemask2x/{slug}_gpu{gpu}"
cfg["log"]["wandb"] = False
dst.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
print(dst)
PY

cd "${TRAIN_DIR}"
conda run -n pytorch python main.py --config "../../configs/bohai_xyz_2x/baselines_xyz_sparsemask2x/$(basename "${RUN_CONFIG}")"
