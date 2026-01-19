#!/bin/bash
###############################################################################
# Script Name : train_pi05.sh
# Author      : Daniel_rmc
# Created     : 2025-10-29
# Description : PI05 训练脚本（基于 Accelerate）
#                  - 参数固定为 --gpu_num=N 指定卡数
#                  - 自动检测最空闲 GPU 并分配
###############################################################################

set -e  # 出错即退出
set -u  # 使用未定义变量时报错

# 统一定位仓库根目录，确保在 scripts_rmc 下运行也能找到路径
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

########################################
# ⚙️ 参数解析：只允许 --gpu_num=N
########################################
GPU_REQUESTED=1  # 默认 1 张卡
VALID_ARG=false
USER_GPU_IDS=""   # 新增：用户指定的物理 GPU 索引（逗号分隔）
FAST_MODE=false    # 新增：快速模式，关闭 compile 与 gradient checkpointing 提升速度

for arg in "$@"; do
  case $arg in
    --gpu_num=*)
      GPU_REQUESTED="${arg#*=}"
      VALID_ARG=true
      ;;
    --gpu_ids=*)
      USER_GPU_IDS="${arg#*=}"
      VALID_ARG=true
      ;;
    --gpu_id=*|--gpu=*)
      USER_GPU_IDS="${arg#*=}"
      GPU_REQUESTED=1
      VALID_ARG=true
      ;;
    --fast|--fast_mode)
      FAST_MODE=true
      VALID_ARG=true
      ;;
    --help|-h)
      echo "用法: $0 [--gpu_num=N] [--gpu_ids=ID[,ID2,...]] [--fast]"
      echo "示例: 单卡用指定卡 --> $0 --gpu_id=1"
      echo "      多卡指定集合 --> $0 --gpu_ids=0,2"
      echo "      快速模式     --> $0 --fast     # 关闭编译与梯度检查点以提速"
      exit 0
      ;;
    *)
      echo "❌ 未知参数: ${arg}"
      echo "👉 正确写法示例: --gpu_num=2 或 --gpu_id=1 / --gpu_ids=0,2 / --fast"
      exit 1
      ;;
  esac
done

if [ "$VALID_ARG" = false ]; then
  echo "ℹ️ 未指定 --gpu_num 参数，默认使用 1 张 GPU 训练。"
fi

if ! [[ "$GPU_REQUESTED" =~ ^[0-9]+$ ]]; then
  echo "❌ 参数 --gpu_num 的值必须是数字，例如 --gpu_num=2"
  exit 1
fi
if [ "$GPU_REQUESTED" -le 0 ]; then
  echo "❌ 参数 --gpu_num 必须大于 0"
  exit 1
fi

########################################
# ⚙️ GPU 检测与选择
########################################
echo "🔍 正在检测 GPU 状态 ..."

if ! command -v nvidia-smi &>/dev/null; then
  echo "❌ 未检测到 nvidia-smi，请确认 CUDA 驱动已安装。"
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

# 选择要用的物理 GPU 索引集合
if [ -n "$USER_GPU_IDS" ]; then
  USED_GPUS="$(echo "$USER_GPU_IDS" | tr -d '[:space:]')"
  if ! [[ "$USED_GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "❌ 参数 --gpu_ids 格式错误，应为逗号分隔的索引，如 --gpu_ids=0,2"
    exit 1
  fi
  IFS=',' read -r -a GPU_IDX_ARR <<< "$USED_GPUS"
  for idx in "${GPU_IDX_ARR[@]}"; do
    if [ "$idx" -lt 0 ] || [ "$idx" -ge "$GPU_COUNT" ]; then
      echo "❌ 指定 GPU 索引 $idx 越界（0..$((GPU_COUNT-1))）"
      exit 1
    fi
  done
  GPU_REQUESTED=${#GPU_IDX_ARR[@]}
else
  # 自动选显存最空闲的 N 张
  USED_GPUS=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | \
    awk '{print NR-1 " " $1}' | sort -k2 -n | head -n"${GPU_REQUESTED}" | \
    awk '{print $1}' | tr '\n' ',' | sed 's/,$//')
fi

export CUDA_VISIBLE_DEVICES="$USED_GPUS"
NUM_PROCESSES="$GPU_REQUESTED"

# 单卡用 cuda:0，多卡用 cuda（交给 accelerate 分配）
if [ "$NUM_PROCESSES" -eq 1 ]; then
  DEVICE="cuda:0"
  POLICY_DEVICE_ARG="--policy.device=cuda:0"
  echo "🟢 单卡训练，使用 GPU ID: ${USED_GPUS}"
else
  DEVICE="cuda"
  POLICY_DEVICE_ARG="--policy.device=cuda"
  echo "🟢 多卡并行训练，GPU IDs: ${USED_GPUS}"
fi

echo "📊 检测到 ${GPU_COUNT} 张 GPU，计划使用 ${NUM_PROCESSES} 张进行训练"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo

#############################
# 🧩 基础配置
#############################
RUN_NAME="pi05_training"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_DIR="$REPO_ROOT/outputs/${RUN_NAME}_${TIMESTAMP}"

# 数据集与模型路径（集中定义，避免重复写串）
DATASET_REPO_ID="local/robot_manipulation_v3_xense_topview"
# 三相机数据集根目录（与 train_smolvla.sh 保持一致）
DATASET_ROOT="/workspace/datasets/transform_topview11251700"
# 预训练模型目录（含 processor 与权重）
PRETRAINED_MODEL_PATH="lerobot/pi05_base"

echo "=============================================="
echo "🚀 启动训练任务: $RUN_NAME"
echo "🕒 时间戳: $TIMESTAMP"
echo "📁 输出目录: $OUTPUT_DIR"
echo "🎯 使用设备: $DEVICE"
echo "🧠 GPU 数: $NUM_PROCESSES"
echo "=============================================="
echo

#############################
# 🧪 训练前自检：确保使用数据集自己的 stats
#############################
# 说明：
# - 按当前 lerobot_train.py 实现：
#   * 若提供了 --policy.pretrained_path（且不 --resume），会把 dataset.meta.stats 作为
#     正规化/反归一化（Normalizer/Unnormalizer）的 stats 覆盖到 processors（优先于 safetensors）。
#   * 即：默认“使用数据集自己的 stats”。
# - 这里做一个可视化检查，打印数据集的 stats 路径与 action/state 的 mean/std（若存在）。

DS_DIR="${DATASET_ROOT%/}"
STATS_JSON="${DS_DIR}/meta/stats.json"

echo "🔎 数据集目录: ${DS_DIR}"
if [ -f "${STATS_JSON}" ]; then
  echo "✅ 发现 stats: ${STATS_JSON}"
  # 用 Python 简单打印关键统计，若键不存在会显示 <missing>
  # 通过 argv 传入路径，heredoc 不涉及变量插值问题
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
pfx("observation.state.mean", get(data, "observation.state", "mean"))
pfx("observation.state.std",  get(data, "observation.state", "std"))
print("-----------------------------")
PY_INSPECT_STATS
else
  echo "⚠️ 未找到 ${STATS_JSON}。训练仍可继续，但将缺失你数据集的统计。"
  echo "   建议：确认录制/转换阶段已写入 meta/stats.json，或使用工具脚本离线计算并写回。"
fi

#############################
# ⚙️ 训练参数
#############################
ACCELERATE_PRECISION="bf16"  # accelerate 支持的 bf16
POLICY_DTYPE="bfloat16"      # lerobot 需要的 bfloat16
PORT=29500
STEPS=60000
BATCH_SIZE=32
SCHEDULER_DECAY=20000
# 每 3000 步保存一次 checkpoint
SAVE_FREQ=3000
# 日志与数据加载（可按需调整）
LOG_FREQ=200
NUM_WORKERS=32

# 根据 FAST_MODE 设置编译与梯度检查点
if [ "$FAST_MODE" = true ]; then
  POLICY_COMPILE_ARG="--policy.compile_model=false"
  POLICY_GC_ARG="--policy.gradient_checkpointing=false"
  echo "⚡ 启用快速模式：关闭 compile 与 gradient checkpointing"
else
  POLICY_COMPILE_ARG="--policy.compile_model=true"
  POLICY_GC_ARG="--policy.gradient_checkpointing=true"
fi

#############################
# 启动训练进行检测
# 将--dataset.root路径改为待测数据集路径
#############################
accelerate launch \
  --num_processes "$NUM_PROCESSES" \
  --mixed_precision "$ACCELERATE_PRECISION" \
  --main_process_port "$PORT" \
  "$REPO_ROOT/src/lerobot/scripts/lerobot_train.py" \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.root="${DATASET_ROOT}" \
  --dataset.tolerance_s=0.00001 \
  --rename_map='{"observation.images.left_camera":"observation.images.camera1","observation.images.right_camera":"observation.images.camera2","observation.images.topview_camera":"observation.images.camera3"}' \
  --policy.type="pi05" \
  --output_dir="$OUTPUT_DIR" \
  --job_name="${RUN_NAME}_${TIMESTAMP}" \
  --policy.repo_id="local/pi05_training" \
  --policy.push_to_hub=false \
  --policy.pretrained_path="${PRETRAINED_MODEL_PATH}" \
  --policy.input_features='{"observation.state":{"type":"STATE","shape":[8]},"observation.images.camera1":{"type":"VISUAL","shape":[3,224,224]},"observation.images.camera2":{"type":"VISUAL","shape":[3,224,224]},"observation.images.camera3":{"type":"VISUAL","shape":[3,224,224]}}' \
  --policy.output_features='{"action":{"type":"ACTION","shape":[7]}}' \
  $POLICY_COMPILE_ARG \
  $POLICY_GC_ARG \
  --wandb.enable=true \
  --wandb.notes="run_${RUN_NAME}_${TIMESTAMP}" \
  --policy.dtype="$POLICY_DTYPE" \
  --steps="$STEPS" \
  --eval_freq=1000 \
  --log_freq="$LOG_FREQ" \
  --num_workers="$NUM_WORKERS" \
  --save_checkpoint=true \
  --save_freq="$SAVE_FREQ" \
  --policy.scheduler_decay_steps="$SCHEDULER_DECAY" \
  $POLICY_DEVICE_ARG \
  --batch_size="$BATCH_SIZE" \
  --policy.normalization_mapping='{"ACTION": "MEAN_STD", "STATE": "MEAN_STD", "VISUAL": "IDENTITY"}'

#############################
# 结束提示
#############################
echo
echo "=============================================="
echo "✅ 训练完成！"
echo "📂 结果保存目录: $OUTPUT_DIR"
echo "🔎 如启用 WandB，可在仪表板中查看训练过程"
echo "=============================================="
