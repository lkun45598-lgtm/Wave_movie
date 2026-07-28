#!/bin/bash
set -uo pipefail

PHYS_GPUS="${PHYS_GPUS:-5,7}"
NPROC="${NPROC:-2}"
PROJECT_ROOT="/data1/user/lz/wave_movie_new"
TRAINING_DIR="${PROJECT_ROOT}/Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked"
DATASET="${PROJECT_ROOT}/outputs/datasets/nz_wavefield_xyz_4x_eventsplit_aligned_offset2_f5to79_seed42"
QUEUE_DIR="${PROJECT_ROOT}/outputs/nz_offset2_fair_all_f5to79_$(date +%Y%m%d_%H%M%S)"
RUN_INDEX="${QUEUE_DIR}/runs.tsv"
FAILED=0

if [[ ! -f "${DATASET}/event_split_manifest.json" ]]; then
  echo "Offset-2 dataset is not ready: ${DATASET}" >&2
  exit 1
fi

mkdir -p "${QUEUE_DIR}"
printf 'model\tstatus\trun_dir\n' > "${RUN_INDEX}"

echo "Offset-2 fair training queue: ${QUEUE_DIR}"
echo "Pairing: LR_(t-2) -> HR_t, target frames 5..79"
echo "Physical GPUs: ${PHYS_GPUS}"
echo "DDP processes: ${NPROC}"
echo "Models: Wavelet-ResShift V3, SwinIR, ResShift, UNet2D, EDSR, FNO2D-highmodes"

export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_BLOCKING_WAIT=1
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${PHYS_GPUS}"
export MPLCONFIGDIR="/tmp/mplconfig-nz-offset2"

run_one() {
  local model_label="$1"
  local slug="$2"
  local config_source="$3"
  local compute_wavelet_stats="${4:-false}"
  local run_dir="${PROJECT_ROOT}/outputs/${slug}_offset2_f5to79_$(date +%Y%m%d_%H%M%S)"

  echo "========================================"
  echo "Starting: ${model_label}"
  echo "Config: ${config_source}"
  echo "Output: ${run_dir}"
  echo "========================================"

  mkdir -p "${run_dir}"
  cp "${config_source}" "${run_dir}/config.yaml"
  sed -i "s|dataset_root:.*$|dataset_root: ${DATASET}|g" "${run_dir}/config.yaml"
  sed -i "s|log_dir:.*$|log_dir: ${run_dir}|g" "${run_dir}/config.yaml"
  sed -i "s|saving_path:.*$|saving_path: ${run_dir}|g" "${run_dir}/config.yaml"

  if [[ "${compute_wavelet_stats}" == "true" ]]; then
    if ! python "${PROJECT_ROOT}/tools/compute_nz_wavelet_stats.py" \
        --config "${run_dir}/config.yaml" \
        --output "${run_dir}/wavelet_stats.json" \
        2>&1 | tee "${run_dir}/wavelet_stats.log"; then
      printf '%s\twavelet_stats_failed\t%s\n' "${model_label}" "${run_dir}" >> "${RUN_INDEX}"
      FAILED=1
      return
    fi
  fi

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
      if [[ "${model_label}" == "Wavelet-ResShift V3" ]]; then
        python tools/viz_nz_wavelet_resshift_multiframe.py \
          --run "${run_dir}" \
          --checkpoint best_model.pth \
          --case S1.HNCZ \
          --frames 5,10,25,40,55,70,79 \
          --device 0 \
          --output-dir "${run_dir}/plots" \
          2>&1 | tee "${run_dir}/test_visualization.log" || true
      fi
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

run_one "Wavelet-ResShift V3" \
  "nz_wavefield_wavelet_resshift_xyz_4x_v3" \
  "${PROJECT_ROOT}/configs/nz_wavefield_wavelet_resshift_xyz_4x_v3.yaml" \
  true
run_one "SwinIR" \
  "nz_wavefield_swinir_xyz_4x" \
  "${PROJECT_ROOT}/configs/nz_wavefield_swinir_xyz_4x.yaml"
run_one "ResShift" \
  "nz_wavefield_resshift_xyz_4x_filtered" \
  "${PROJECT_ROOT}/configs/nz_wavefield_resshift_xyz_4x_filtered.yaml"
run_one "UNet2D" \
  "nz_wavefield_unet2d_xyz_4x" \
  "${PROJECT_ROOT}/configs/nz_wavefield_unet2d_xyz_4x.yaml"
run_one "EDSR" \
  "nz_wavefield_edsr_xyz_4x" \
  "${PROJECT_ROOT}/configs/nz_wavefield_edsr_xyz_4x.yaml"
run_one "FNO2D-highmodes" \
  "nz_wavefield_fno2d_xyz_4x_highmodes" \
  "${PROJECT_ROOT}/configs/nz_wavefield_fno2d_xyz_4x_highmodes.yaml"

echo "Offset-2 training queue finished. Index: ${RUN_INDEX}"
exit "${FAILED}"
