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

SANITY_CONFIG="${CONFIG_DIR}/sanity_$(basename "${SRC_CONFIG}")"

python - "${SRC_CONFIG}" "${SANITY_CONFIG}" "${GPU_ID}" <<'PY'
from pathlib import Path
import sys
import yaml

src, dst, gpu = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
stem = src.stem.replace("_200ep", "")
cfg["train"]["device"] = gpu
cfg["train"]["device_ids"] = [gpu]
cfg["train"]["epochs"] = 3
cfg["train"]["eval_freq"] = 1
cfg["train"]["ckpt_freq"] = 1
cfg["train"]["saving_ckpt"] = False
cfg["data"]["train_batchsize"] = min(int(cfg["data"].get("train_batchsize", 8)), 8)
cfg["data"]["eval_batchsize"] = min(int(cfg["data"].get("eval_batchsize", 8)), 8)
cfg["data"]["num_workers"] = 0
cfg["log"]["log_dir"] = f"/data1/user/lz/wave_movie/testouts/baselines_xyz_sparsemask2x/sanity_{stem}"
cfg["log"]["wandb"] = False
dst.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
print(dst)
PY

cd "${TRAIN_DIR}"
conda run -n pytorch python main.py --config "../../configs/bohai_xyz_2x/baselines_xyz_sparsemask2x/$(basename "${SANITY_CONFIG}")"
