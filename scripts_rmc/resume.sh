#!/bin/bash
###############################################################################
# Script Name : resume.sh
# Description : 从已有 checkpoint 恢复 SmolVLA 训练到新输出目录
###############################################################################

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

########################################
# 可调参数
########################################
# 修改为你要恢复的 train_config.json 路径（注意是 train_config.json 不是 config.json）
RESUME_CONFIG_PATH="/workspace/lerobot/outputs/diffusion_training_20251209_231526/checkpoints/117000/pretrained_model/train_config.json"
export NCCL_DEBUG=INFO

# 【核心修复】禁用 IB 和 P2P，解决死锁问题；当出现多卡间通信，堵塞，某个cuda核心主进程堵塞导致死锁时使用
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

GPU_REQUESTED=1
VALID_ARG=false

# 解析参数，支持 "--gpu_num=2" 与 "--gpu_num 2" 两种形式；config_path 同理
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu_num=*)
      GPU_REQUESTED="${1#*=}"
      VALID_ARG=true
      shift
      ;;
    --gpu_num)
      if [[ $# -ge 2 ]]; then
        GPU_REQUESTED="$2"
        VALID_ARG=true
        shift 2
      else
        echo "❌ --gpu_num 需要一个数值参数，例如 --gpu_num 2"
        exit 1
      fi
      ;;
    --config_path=*)
      RESUME_CONFIG_PATH="${1#*=}"
      VALID_ARG=true
      shift
      ;;
    --config_path)
      if [[ $# -ge 2 ]]; then
        RESUME_CONFIG_PATH="$2"
        VALID_ARG=true
        shift 2
      else
        echo "❌ --config_path 需要一个路径参数，例如 --config_path /path/to/train_config.json"
        exit 1
      fi
      ;;
    --help|-h)
      echo "用法: $0 [--gpu_num=N|--gpu_num N] [--config_path=PATH|--config_path PATH]"
      echo "示例: $0 --gpu_num=2 --config_path /workspace/.../train_config.json"
      exit 0
      ;;
    *)
      echo "❌ 未知参数: $1"
      echo "示例: $0 --gpu_num=2 --config_path /workspace/.../train_config.json"
      exit 1
      ;;
  esac
done

if ! [[ "$GPU_REQUESTED" =~ ^[0-9]+$ ]]; then
  echo "❌ 参数 --gpu_num 必须为数字"
  exit 1
fi
if [ "$GPU_REQUESTED" -le 0 ]; then
  echo "❌ 参数 --gpu_num 必须大于 0"
  exit 1
fi

########################################
# 检查 GPU 并自动选择空闲 GPU
########################################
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
else
  DEVICE="cuda"
fi

echo "🧠 使用 GPU: $CUDA_VISIBLE_DEVICES"

echo "🔗 使用的 config_path: $RESUME_CONFIG_PATH"
if [ ! -f "$RESUME_CONFIG_PATH" ]; then
  echo "❌ 找不到 config_path 文件: $RESUME_CONFIG_PATH"
  exit 1
fi

########################################
# 输出目录 & 日志
########################################
RUN_NAME="diffusion_resume"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_DIR="$REPO_ROOT/outputs/${RUN_NAME}_${TIMESTAMP}_resume"
LOG_DIR="$OUTPUT_DIR/logs"
LOG_FILE="$LOG_DIR/train_${TIMESTAMP}.txt"

mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

ACCELERATE_PRECISION=${ACCELERATE_PRECISION:-bf16}
PORT=${PORT:-29501}

accelerate launch \
  --num_processes "$NUM_PROCESSES" \
  --mixed_precision "$ACCELERATE_PRECISION" \
  --main_process_port "$PORT" \
  "$REPO_ROOT/src/lerobot/scripts/lerobot_train.py" \
  --output_dir="$OUTPUT_DIR" \
  --job_name="${RUN_NAME}_${TIMESTAMP}" \
  --resume=true \
  --config_path="$RESUME_CONFIG_PATH" \
  --wandb.enable=true \
  --wandb.disable_artifact=true \
  --wandb.notes="run_${RUN_NAME}_${TIMESTAMP}"

echo
echo "=============================================="
echo "✅ 续训启动完成"
echo "📂 输出保存目录: $OUTPUT_DIR"
echo "=============================================="