#!/bin/bash
set -uo pipefail

PHYS_GPUS="${PHYS_GPUS:-0,1,2,3}"
NPROC=4
PROJECT_ROOT="/data1/user/lz/wave_movie_new"
TRAINING_DIR="${PROJECT_ROOT}/Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked"
DATASET="${PROJECT_ROOT}/outputs/datasets/nz_wavefield_xyz_4x_eventsplit_aligned_f80_seed42"
QUEUE_DIR="${PROJECT_ROOT}/outputs/nz_fair_baselines_eventsplit_aligned_f80_$(date +%Y%m%d_%H%M%S)"
RUN_INDEX="${QUEUE_DIR}/runs.tsv"
FAILED=0

if [[ ! -f "${DATASET}/event_split_manifest.json" ]]; then
  echo "Aligned event-split dataset is not ready: ${DATASET}" >&2
  exit 1
fi

mkdir -p "${QUEUE_DIR}"
printf 'model\tstatus\trun_dir\n' > "${RUN_INDEX}"

echo "Fair baseline queue: ${QUEUE_DIR}"
echo "Physical GPUs: ${PHYS_GPUS}"
echo "Models: EDSR, UNet2D, SwinIR, FNO2D-highmodes, ResShift"

# Do not compete with the active V3 train + post-training inference process.
while pgrep -f '[r]un_nz_wavelet_resshift_xyz_4gpu_v3.sh' >/dev/null; do
  echo "V3 is still using the requested GPUs; baseline queue is waiting..."
  sleep 30
done

export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_BLOCKING_WAIT=1
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${PHYS_GPUS}"
export MPLCONFIGDIR="/tmp/mplconfig-nz-fair-baselines"

run_one() {
  local model_label="$1"
  local slug="$2"
  local config_source="$3"
  local run_dir="${PROJECT_ROOT}/outputs/${slug}_eventsplit_aligned_f80_$(date +%Y%m%d_%H%M%S)"

  echo "========================================"
  echo "Starting fair baseline: ${model_label}"
  echo "Config: ${config_source}"
  echo "Output: ${run_dir}"
  echo "========================================"

  mkdir -p "${run_dir}"
  cp "${config_source}" "${run_dir}/config.yaml"
  sed -i "s|log_dir:.*$|log_dir: ${run_dir}|g" "${run_dir}/config.yaml"
  sed -i "s|saving_path:.*$|saving_path: ${run_dir}|g" "${run_dir}/config.yaml"

  cd "${TRAINING_DIR}"
  if torchrun --nproc_per_node="${NPROC}" main_ddp.py \
      --config "${run_dir}/config.yaml" \
      2>&1 | tee "${run_dir}/training.log"; then
    cd "${PROJECT_ROOT}"
    if python tools/evaluate_nz_wavelet_resshift.py \
        --run "${run_dir}" \
        --checkpoint best_model.pth \
        --num-samples 500 \
        --output physical_metrics_test500.json \
        2>&1 | tee "${run_dir}/test_inference.log"; then
      printf '%s\tcomplete\t%s\n' "${model_label}" "${run_dir}" >> "${RUN_INDEX}"
    else
      printf '%s\tevaluation_failed\t%s\n' "${model_label}" "${run_dir}" >> "${RUN_INDEX}"
      FAILED=1
    fi
  else
    cd "${PROJECT_ROOT}"
    printf '%s\ttraining_failed\t%s\n' "${model_label}" "${run_dir}" >> "${RUN_INDEX}"
    FAILED=1
  fi
}

run_one "EDSR" \
  "nz_wavefield_edsr_xyz_4x" \
  "${PROJECT_ROOT}/configs/nz_wavefield_edsr_xyz_4x.yaml"
run_one "UNet2D" \
  "nz_wavefield_unet2d_xyz_4x" \
  "${PROJECT_ROOT}/configs/nz_wavefield_unet2d_xyz_4x.yaml"
run_one "SwinIR" \
  "nz_wavefield_swinir_xyz_4x" \
  "${PROJECT_ROOT}/configs/nz_wavefield_swinir_xyz_4x.yaml"
run_one "FNO2D-highmodes" \
  "nz_wavefield_fno2d_xyz_4x_highmodes" \
  "${PROJECT_ROOT}/configs/nz_wavefield_fno2d_xyz_4x_highmodes.yaml"
run_one "ResShift" \
  "nz_wavefield_resshift_xyz_4x_filtered" \
  "${PROJECT_ROOT}/configs/nz_wavefield_resshift_xyz_4x_filtered.yaml"

echo "Baseline queue finished. Index: ${RUN_INDEX}"
exit "${FAILED}"
