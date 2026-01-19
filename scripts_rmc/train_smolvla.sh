#!/bin/bash
###############################################################################
# Script Name : train_smolvla.sh
# Description : SmolVLA 多 GPU 从头训练脚本（Accelerate）
###############################################################################

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

########################################
# 解析命令行参数：只允许 --gpu_num=N
########################################

GPU_REQUESTED=1
VALID_ARG=false

for arg in "$@"; do
  case $arg in
    --gpu_num=*)
      GPU_REQUESTED="${arg#*=}"
      VALID_ARG=true
      ;;
    --help|-h)
      echo "用法: $0 [--gpu_num=N]"
      echo "示例: $0 --gpu_num=2"
      exit 0
      ;;
    *)
      echo "❌ 未知参数: ${arg}"
      echo "👉 正确写法示例: --gpu_num=2"
      exit 1
      ;;
  esac
done

if [ "$VALID_ARG" = false ]; then
  echo "ℹ️ 未指定 --gpu_num，默认使用 1 张 GPU。"
fi

if ! [[ "$GPU_REQUESTED" =~ ^[0-9]+$ ]]; then
  echo "❌ 参数 --gpu_num 的值必须是数字"
  exit 1
fi
if [ "$GPU_REQUESTED" -le 0 ]; then
  echo "❌ 参数 --gpu_num 必须大于 0"
  exit 1
fi

########################################
# 检查 GPU 并自动选择空闲 GPU
########################################
echo "🔍 正在检测 GPU 状态 ..."

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "❌ 未检测到 nvidia-smi，请确认已安装 CUDA 驱动。"
  exit 1
fi

GPU_COUNT=$(nvidia-smi -L | wc -l)
if [ "$GPU_COUNT" -eq 0 ]; then
  echo "❌ 未检测到任何 GPU。"
  exit 1
fi

if [ "$GPU_REQUESTED" -gt "$GPU_COUNT" ]; then
  echo "⚠️ 请求的 GPU 数量 ($GPU_REQUESTED) 超过可用数量 ($GPU_COUNT)，自动使用全部 $GPU_COUNT 张。"
  GPU_REQUESTED=$GPU_COUNT
fi

echo "✅ 检测到 ${GPU_COUNT} 张 GPU，可用设备如下："
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader

FREE_GPUS=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits |
  awk '{print NR-1 " " $1}' | sort -k2 -n | head -n"${GPU_REQUESTED}" | awk '{print $1}' | tr '\n' ',' | sed 's/,$//')

export CUDA_VISIBLE_DEVICES="$FREE_GPUS"
NUM_PROCESSES="$GPU_REQUESTED"

if [ "$NUM_PROCESSES" -eq 1 ]; then
  DEVICE="cuda:0"
  echo "🟢 单卡训练，使用 GPU ID: ${FREE_GPUS}"
else
  DEVICE="cuda"
  echo "🟢 启用多卡并行训练，GPU IDs: ${FREE_GPUS}"
fi

echo "📊 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo

########################################
# 基础配置
########################################
RUN_NAME="smolvla_training"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_DIR="$REPO_ROOT/outputs/${RUN_NAME}_${TIMESTAMP}"

echo "=============================================="
echo "🚀 启动训练任务: $RUN_NAME"
echo "🕒 时间戳: $TIMESTAMP"
echo "📁 输出目录: $OUTPUT_DIR"
echo "🎯 使用设备: $DEVICE"
echo "🧠 GPU数量: $NUM_PROCESSES"
echo "=============================================="
echo

# 数据集与模型路径
DATASET_REPO_ID="local/robot_manipulation_v3_xense_topview"
DATASET_ROOT="/workspace/datasets/transform_topview11251700"
SMOLVLA_BASE_PATH="lerobot/smolvla_base"
POLICY_REPO_ID="local/smolvla_training"

# 数据集自检
DS_DIR="${DATASET_ROOT%/}"
STATS_JSON="${DS_DIR}/meta/stats.json"
INFO_JSON="${DS_DIR}/meta/info.json"

echo "🔎 数据集目录: ${DS_DIR}"
if [ -f "${STATS_JSON}" ]; then
  echo "✅ 发现 stats: ${STATS_JSON}"
  python - "${STATS_JSON}" << 'PY_INSPECT_STATS' || true
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
try:
  data = json.loads(path.read_text())
except Exception as e:
  print(f"[WARN] 无法读取 {path}: {e}")
  sys.exit(0)

def get(lst, *keys):
  cur = lst
  try:
    for k in keys:
      cur = cur[k]
    return cur
  except Exception:
    return None

def pfx(name, val):
  if val is None:
    print(f"{name}: <missing>")
  else:
    print(f"{name}: {val}")

print("--- Dataset stats preview ---")
pfx("action.mean", get(data, "action", "mean"))
pfx("action.std",  get(data, "action", "std"))
pfx("observation.state.mean", get(data, "observation", "state", "mean"))
pfx("observation.state.std",  get(data, "observation", "state", "std"))
print("-----------------------------")
PY_INSPECT_STATS
else
  echo "⚠️ 未找到 ${STATS_JSON}。"
fi

########################################
# 训练参数
########################################
EPOCHS_REQUESTED=200
TOTAL_FRAMES=$(jq '.total_frames' "${INFO_JSON}" 2>/dev/null || echo 53820)
BATCH_SIZE=32
GLOBAL_BATCH_SIZE=$(( BATCH_SIZE * NUM_PROCESSES ))
STEPS_PER_EPOCH=$(( (TOTAL_FRAMES + GLOBAL_BATCH_SIZE - 1) / GLOBAL_BATCH_SIZE ))
STEPS=$((EPOCHS_REQUESTED * STEPS_PER_EPOCH))
SAVE_FREQ=$((10 * STEPS_PER_EPOCH))
EVAL_FREQ=$((1 * STEPS_PER_EPOCH))
ACCELERATE_PRECISION="bf16"
PORT=29501
LOG_FREQ=$((STEPS_PER_EPOCH / 100))
NUM_WORKERS=32

echo "----------------------------------------------"
echo "Total Epochs: ${EPOCHS_REQUESTED}"
echo "Dataset Frames: ${TOTAL_FRAMES}"
echo "Per-device Batch Size: ${BATCH_SIZE}"
echo "World Size: ${NUM_PROCESSES}"
echo "Global Batch Size: ${GLOBAL_BATCH_SIZE}"
echo "Steps per Epoch: ${STEPS_PER_EPOCH}"
echo "Total Steps: ${STEPS}"
echo "Save Frequency: every ${SAVE_FREQ} steps"
echo "Eval Frequency: every ${EVAL_FREQ} steps"
echo "----------------------------------------------"
echo

########################################
# 启动训练（从头）
########################################
export PYTHONWARNINGS="ignore"
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0
export NCCL_P2P_DISABLE=0
export CUDA_LAUNCH_BLOCKING=1

accelerate launch \
  --num_processes "$NUM_PROCESSES" \
  --mixed_precision "$ACCELERATE_PRECISION" \
  --main_process_port "$PORT" \
  "$REPO_ROOT/src/lerobot/scripts/lerobot_train.py" \
  --policy.path="${SMOLVLA_BASE_PATH}" \
  --policy.repo_id="${POLICY_REPO_ID}" \
  --policy.empty_cameras=1 \
  --policy.push_to_hub=false \
  --policy.input_features='{"observation.state":{"type":"STATE","shape":[8]},"observation.images.camera1":{"type":"VISUAL","shape":[3,480,640]},"observation.images.camera2":{"type":"VISUAL","shape":[3,480,640]},"observation.images.camera3":{"type":"VISUAL","shape":[3,480,640]}}' \
  --policy.output_features='{"action":{"type":"ACTION","shape":[7]}}' \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.root="${DATASET_ROOT}" \
  --dataset.tolerance_s=0.00001 \
  --rename_map='{"observation.images.left_camera":"observation.images.camera1","observation.images.right_camera":"observation.images.camera2","observation.images.topview_camera":"observation.images.camera3"}' \
  --output_dir="${OUTPUT_DIR}" \
  --job_name="${RUN_NAME}_${TIMESTAMP}" \
  --batch_size="${BATCH_SIZE}" \
  --steps="${STEPS}" \
  --num_workers="${NUM_WORKERS}" \
  --save_checkpoint=true \
  --save_freq="${SAVE_FREQ}" \
  --log_freq="${LOG_FREQ}" \
  --eval_freq="${EVAL_FREQ}" \
  --wandb.enable=true \
  --wandb.disable_artifact=true \
  --wandb.notes="run_${RUN_NAME}_${TIMESTAMP}"

echo
echo "=============================================="
echo "✅ 训练完成！"
echo "📂 输出保存目录: $OUTPUT_DIR"
echo "=============================================="
