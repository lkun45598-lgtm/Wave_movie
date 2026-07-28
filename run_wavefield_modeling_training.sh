#!/bin/bash
# Wavefield-modeling 数据集训练脚本
# 使用说明: bash run_wavefield_modeling_training.sh [edsr|resshift] [gpu_id]

set -e

MODEL=${1:-edsr}
GPU=${2:-3}

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Wavefield-modeling Training Script${NC}"
echo -e "${GREEN}========================================${NC}"
echo -e "Model: ${YELLOW}${MODEL}${NC}"
echo -e "GPU: ${YELLOW}${GPU}${NC}"
echo ""

# 设置路径
PROJECT_ROOT="/data1/user/lz/wave_movie_new"
TRAINING_DIR="${PROJECT_ROOT}/Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked"
DATASET_ROOT="/data/Wavefield-modeling/oceannpy_vz_4x"

# 检查数据集
if [ ! -d "$DATASET_ROOT" ]; then
    echo -e "${RED}错误: 数据集不存在: ${DATASET_ROOT}${NC}"
    echo "请先运行: python tools/build_wavefield_modeling_dataset.py"
    exit 1
fi

# 统计数据集样本数
TRAIN_SAMPLES=$(find "${DATASET_ROOT}/train/hr/Vz" -name "*.npy" 2>/dev/null | wc -l)
VALID_SAMPLES=$(find "${DATASET_ROOT}/valid/hr/Vz" -name "*.npy" 2>/dev/null | wc -l)
TEST_SAMPLES=$(find "${DATASET_ROOT}/test/hr/Vz" -name "*.npy" 2>/dev/null | wc -l)

echo -e "${GREEN}数据集统计:${NC}"
echo "  训练集: ${TRAIN_SAMPLES} 样本"
echo "  验证集: ${VALID_SAMPLES} 样本"
echo "  测试集: ${TEST_SAMPLES} 样本"
echo ""

if [ "$TRAIN_SAMPLES" -eq 0 ]; then
    echo -e "${RED}错误: 训练集为空，请先构建数据集${NC}"
    exit 1
fi

# 检查GPU
if ! nvidia-smi -i $GPU &>/dev/null; then
    echo -e "${RED}错误: GPU ${GPU} 不可用${NC}"
    exit 1
fi

GPU_NAME=$(nvidia-smi -i $GPU --query-gpu=name --format=csv,noheader)
GPU_FREE=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits)
echo -e "${GREEN}GPU信息:${NC}"
echo "  设备: ${GPU_NAME}"
echo "  空闲显存: ${GPU_FREE} MiB"
echo ""

# 根据模型选择配置
if [ "$MODEL" = "edsr" ]; then
    CONFIG="${PROJECT_ROOT}/configs/wavefield_modeling_edsr_vz_4x.yaml"
    OUTPUT_DIR="${PROJECT_ROOT}/outputs/wavefield_modeling_edsr_vz_4x_$(date +%Y%m%d_%H%M%S)"
    EPOCHS=500
    EVAL_FREQ=25
elif [ "$MODEL" = "resshift" ]; then
    echo -e "${RED}ResShift配置尚未创建，请使用 edsr${NC}"
    exit 1
else
    echo -e "${RED}错误: 不支持的模型 '${MODEL}'${NC}"
    echo "支持的模型: edsr"
    exit 1
fi

# 检查配置文件
if [ ! -f "$CONFIG" ]; then
    echo -e "${RED}错误: 配置文件不存在: ${CONFIG}${NC}"
    exit 1
fi

echo -e "${GREEN}训练配置:${NC}"
echo "  配置文件: ${CONFIG}"
echo "  输出目录: ${OUTPUT_DIR}"
echo "  训练轮数: ${EPOCHS}"
echo "  评估频率: 每 ${EVAL_FREQ} 轮"
echo ""

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 复制并修改配置
cp "$CONFIG" "${OUTPUT_DIR}/config.yaml"

# 修改GPU设备
sed -i "s/device: [0-9]/device: ${GPU}/g" "${OUTPUT_DIR}/config.yaml"
sed -i "s/device_ids:.*$/device_ids: [${GPU}]/g" "${OUTPUT_DIR}/config.yaml"
sed -i "s|log_dir:.*$|log_dir: ${OUTPUT_DIR}|g" "${OUTPUT_DIR}/config.yaml"
sed -i "s|saving_path:.*$|saving_path: ${OUTPUT_DIR}|g" "${OUTPUT_DIR}/config.yaml"

echo -e "${YELLOW}===== 开始训练 =====${NC}"
echo "日志保存到: ${OUTPUT_DIR}/training.log"
echo ""

# 切换到训练目录
cd "$TRAINING_DIR"

# 启动训练
CUDA_VISIBLE_DEVICES=$GPU python main.py \
    --config "${OUTPUT_DIR}/config.yaml" \
    --mode train \
    2>&1 | tee "${OUTPUT_DIR}/training.log"

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}训练完成!${NC}"
echo -e "${GREEN}========================================${NC}"
echo "输出目录: ${OUTPUT_DIR}"
echo "最佳模型: ${OUTPUT_DIR}/best_model.pth"
echo "日志文件: ${OUTPUT_DIR}/training.log"
echo ""
echo -e "运行预测: ${YELLOW}cd ${TRAINING_DIR} && python main.py --config ${OUTPUT_DIR}/config.yaml --mode predict${NC}"
