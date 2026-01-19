#!/bin/bash
###############################################################################
# Script Name : train_act.sh
# Author      : rmc
# Created     : 2025-11-14
# Description : ACT 训练脚本（基于 Accelerate，多/单卡自动选择）
#                - 支持 --gpu_num / --gpu_id(s) 选择卡
#                - 使用 lerobot-train 标准入口
###############################################################################

set -e  # 出错即退出
set -u  # 使用未定义变量时报错

# 统一定位仓库根目录，确保在 scripts_rmc 下运行也能找到路径
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# 基础加速：避免与 DataLoader 线程过度竞争（常见于多 worker 情况）
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

########################################
# ⚙️ 参数解析：GPU 相关
########################################
GPU_REQUESTED=1   # 默认 1 张卡
USER_GPU_IDS=""   # 用户指定物理 GPU 索引（逗号分隔）
ACCELERATE_PRECISION="bf16"  # accelerate: fp16/bf16/none
VIDEO_BACKEND=""            # 可选: 留空=按代码默认; 也可设 torchcodec, pyav, video_reader, 或 torchcodec-cuda(实验性GPU解码)
USER_NUM_WORKERS=""          # 可选: --num_workers= 覆盖自动推断

for arg in "$@"; do
  case $arg in
    --gpu_num=*)
      GPU_REQUESTED="${arg#*=}"
      ;;
    --gpu_ids=*)
      USER_GPU_IDS="${arg#*=}"
      ;;
    --gpu_id=*|--gpu=*)
      USER_GPU_IDS="${arg#*=}"
      GPU_REQUESTED=1
      ;;
    --help|-h)
      echo "用法: $0 [--gpu_num=N] [--gpu_ids=ID[,ID2,...]] [--gpu_id=ID]"
      echo "说明: 自动选择最空闲的 GPU；也可显式指定索引"
      exit 0
      ;;
    --video_backend=*)
      VIDEO_BACKEND="${arg#*=}"
      ;;
    --num_workers=*)
      USER_NUM_WORKERS="${arg#*=}"
      ;;
    *)
      ;;
  esac
done

if ! [[ "$GPU_REQUESTED" =~ ^[0-9]+$ ]]; then
  echo "❌ 参数 --gpu_num 的值必须是数字，例如 --gpu_num=2"; exit 1
fi
if [ "$GPU_REQUESTED" -le 0 ]; then
  echo "❌ 参数 --gpu_num 必须大于 0"; exit 1
fi

########################################
# 🔍 GPU 检测与选择
########################################
echo "🔍 正在检测 GPU 状态 ..."
if ! command -v nvidia-smi &>/dev/null; then
  echo "❌ 未检测到 nvidia-smi，请确认 CUDA 驱动已安装。"; exit 1
fi

GPU_COUNT=$(nvidia-smi -L | wc -l)
if [ "$GPU_COUNT" -eq 0 ]; then
  echo "❌ 未检测到任何 GPU。"; exit 1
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
    echo "❌ 参数 --gpu_ids 格式错误，应为逗号分隔的索引，如 --gpu_ids=0,2"; exit 1
  fi
  IFS=',' read -r -a GPU_IDX_ARR <<< "$USED_GPUS"
  for idx in "${GPU_IDX_ARR[@]}"; do
    if [ "$idx" -lt 0 ] || [ "$idx" -ge "$GPU_COUNT" ]; then
      echo "❌ 指定 GPU 索引 $idx 越界（0..$((GPU_COUNT-1))）"; exit 1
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

echo "📊 计划使用 ${NUM_PROCESSES} 张 GPU 进行训练"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

########################################
# 🧩 训练配置（按需修改这些变量）
########################################
RUN_NAME="act_training"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_DIR="$REPO_ROOT/outputs/${RUN_NAME}_${TIMESTAMP}"

# 数据集（自采本地数据集）
DATASET_REPO_ID="local/robot_manipulation_v3_xense"   # 你的本地/自采数据集标识
DATASET_ROOT="/workspace/lerobot/datasets/transform_topview"   # 宿主/容器内路径，按需修改
# 图像增强保持默认：不在脚本中显式覆盖 enable 标志（用户需求）

# ACT 超参数（保守默认，建议先用默认跑通）
CHUNK_SIZE=20           # 每次预测的动作序列长度（环境步）
N_ACTION_STEPS=20       # 每次环境执行的步数（<= CHUNK_SIZE）
DIM_MODEL=512           # Transformer 维度

# 训练过程（改为按 epoch 计算，与 smolvla 保持一致）
EPOCHS_REQUESTED=${EPOCHS_REQUESTED:-400}
BATCH_SIZE=${BATCH_SIZE:-32}
LOG_FREQ=${LOG_FREQ:-200}
PORT=29501
# 自动推断/覆盖 num_workers
if [ -n "$USER_NUM_WORKERS" ]; then
  if ! [[ "$USER_NUM_WORKERS" =~ ^[0-9]+$ ]]; then
    echo "❌ --num_workers 必须是数字"; exit 1
  fi
  NUM_WORKERS="$USER_NUM_WORKERS"
else
  CPU_CORES=$(grep -c ^processor /proc/cpuinfo 2>/dev/null || nproc || echo 8)
  AUTO_W=$(( CPU_CORES / 2 ))
  [ "$AUTO_W" -lt 8 ] && AUTO_W=8
  [ "$AUTO_W" -gt 32 ] && AUTO_W=32
  NUM_WORKERS="$AUTO_W"
fi
echo "🧵 DataLoader num_workers=$NUM_WORKERS (CPU cores=${CPU_CORES:-?})"

########################################
# 🔎 训练前自检：数据集 stats
########################################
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

def get(d, *keys):
  cur = d
  try:
    for k in keys:
      cur = cur[k]
    return cur
  except Exception:
    return None

def pfx(name, val):
  print(f"{name}: {val if val is not None else '<missing>'}")

print("--- Dataset stats preview ---")
pfx("action.mean", get(data, "action", "mean"))
pfx("action.std",  get(data, "action", "std"))
pfx("observation.state.mean", get(data, "observation.state", "mean"))
pfx("observation.state.std",  get(data, "observation.state", "std"))
print("-----------------------------")
PY_INSPECT_STATS
else
  echo "⚠️ 未找到 ${STATS_JSON}。训练仍可继续，但将缺失你数据集的统计。"
  echo "   建议：确认录制/转换阶段已写入 meta/stats.json，或离线计算后写回。"
fi

# 依据数据集帧数与批大小计算 steps_per_epoch/steps/save_freq/eval_freq
TOTAL_FRAMES=$(jq '.total_frames' "${INFO_JSON}" 2>/dev/null || echo 53820)
GLOBAL_BATCH_SIZE=$(( BATCH_SIZE * NUM_PROCESSES ))
STEPS_PER_EPOCH=$(( (TOTAL_FRAMES + GLOBAL_BATCH_SIZE - 1) / GLOBAL_BATCH_SIZE ))
STEPS=$(( EPOCHS_REQUESTED * STEPS_PER_EPOCH ))
SAVE_FREQ=$(( 10 * STEPS_PER_EPOCH ))
EVAL_FREQ=$(( 1 * STEPS_PER_EPOCH ))

echo
echo "=============================================="
echo "🚀 启动训练任务: $RUN_NAME"
echo "🕒 时间戳: $TIMESTAMP"
echo "📁 输出目录: $OUTPUT_DIR"
echo "🧠 GPU 数: $NUM_PROCESSES"
echo "🎯 设备: $DEVICE"
echo "🎛️ ACT: chunk_size=$CHUNK_SIZE, n_action_steps=$N_ACTION_STEPS, dim_model=$DIM_MODEL"
echo "📊 Epochs: ${EPOCHS_REQUESTED}, Total Frames: ${TOTAL_FRAMES}"
echo "📦 Per-device Batch: ${BATCH_SIZE}, Global Batch: ${GLOBAL_BATCH_SIZE}"
echo "🧮 Steps per Epoch: ${STEPS_PER_EPOCH}, Total Steps: ${STEPS}"
echo "💾 Save freq: every ${SAVE_FREQ} steps, 🔍 Eval freq: every ${EVAL_FREQ} steps"
echo "=============================================="
echo

########################################
# 🚀 启动训练（Accelerate + lerobot-train）
########################################
# 运行期加速相关环境变量（可按需扩展）
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-32}
export TOKENIZERS_PARALLELISM=false

accelerate launch \
  --num_processes "$NUM_PROCESSES" \
  --mixed_precision "$ACCELERATE_PRECISION" \
  --main_process_port "$PORT" \
  "$(which lerobot-train)" \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.root="${DATASET_ROOT}" \
  --policy.type=act \
  --policy.dim_model="${DIM_MODEL}" \
  --policy.n_action_steps="${N_ACTION_STEPS}" \
  --policy.chunk_size="${CHUNK_SIZE}" \
  ${POLICY_DEVICE_ARG} \
  --policy.push_to_hub=false \
  --output_dir="$OUTPUT_DIR" \
  --job_name="${RUN_NAME}_${TIMESTAMP}" \
  --wandb.enable=true \
  --wandb.notes="run_${RUN_NAME}_${TIMESTAMP}" \
  --steps="$STEPS" \
  --eval_freq="$EVAL_FREQ" \
  --log_freq="$LOG_FREQ" \
  --num_workers="$NUM_WORKERS" \
  --save_checkpoint=true \
  --save_freq="$SAVE_FREQ" \
  --batch_size="$BATCH_SIZE"

########################################
# ✅ 结束提示
########################################
echo
echo "=============================================="
echo "✅ 训练完成！"
echo "📂 结果保存目录: $OUTPUT_DIR"
echo "🔎 如启用 WandB，可在仪表板中查看训练过程"
echo "=============================================="
