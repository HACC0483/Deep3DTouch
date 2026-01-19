#!/usr/bin/env bash
###############################################################################
# Script Name : eval_libero.sh
# Author      : Daniel_rmc (style aligned)
# Created     : 2025-11-06
# Description : Libero 评估脚本（基于 lerobot-eval）
#                  - 自动设置 EGL 无头渲染
#                  - 统一参数入口，友好的中文注释与打印
#                  - 输出日志与结果到 outputs/eval/
#
# 用法示例：
#   bash eval_libero.sh                          # 使用全部默认参数
#   bash eval_libero.sh --dry-run                # 仅打印命令，不执行
#   bash eval_libero.sh \
#     --policy_path=./model_save/pi05_libero_finetuned \
#     --n_episodes=20 --batch_size=1 --device=cuda
#
# 注意：包含 JSON 的参数（例如 --rename_map）请使用引号包裹：
#   --rename_map='{"observation.images.empty_camera_0":"observation.images.image"}'
###############################################################################

set -e  # 出错即退出
set -u  # 使用未定义变量时报错

########################################
# ⚙️ 环境准备：EGL 无头渲染
########################################
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

########################################
# 📁 目录与时间戳
########################################
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

########################################
# 🧩 默认参数（可被命令行覆盖）
########################################
TASKS="libero_spatial,libero_object,libero_goal,libero_10"
BATCH_SIZE=1
N_EPISODES=10
# 默认策略路径（请根据实际情况修改或通过 --policy_path 覆盖）
POLICY_PATH="$REPO_ROOT/outputs/model_save/pretrained_model"
N_ACTION_STEPS=10
DEVICE="cuda"
# 缺省将环境提供的 image / image2 重命名为策略期望的 left_camera / right_camera
# 如你的策略只用单目，可只保留一个映射，例如：
#   RENAME_MAP='{"observation.images.image": "observation.images.left_camera"}'
RENAME_MAP='{"observation.images.image": "observation.images.left_camera", "observation.images.image2": "observation.images.right_camera"}'
RENAME_MAP='{"observation.images.image": "observation.images.left_camera", "observation.images.image2": "observation.images.right_camera"}'

# 输出位置
OUTPUT_DIR="$REPO_ROOT/outputs/eval/eval_${TIMESTAMP}"
LOG_DIR="$REPO_ROOT/outputs/eval/logs"
LOG_FILE="$LOG_DIR/eval_${TIMESTAMP}.log"

########################################
# 🧭 参数解析
########################################
DRY_RUN=0
print_help() {
  cat << EOF
用法: bash eval_libero.sh [选项]

常用选项：
  --tasks=LIST                 评估任务列表（逗号分隔）
                               默认: ${TASKS}
  --batch_size=N               每批环境数量（与 vec env 对应）默认: ${BATCH_SIZE}
  --n_episodes=N               每个任务评估轮数          默认: ${N_EPISODES}
  --policy_path=PATH           预训练策略目录（含 config.json 和 model.safetensors）
                               默认: ${POLICY_PATH}
  --n_action_steps=N           每步 action 重复步数      默认: ${N_ACTION_STEPS}
  --device=cpu|cuda|cuda:0     推理设备                   默认: ${DEVICE}
  --max_parallel_tasks=N       最大并发任务数（线程池）   默认: ${MAX_PARALLEL_TASKS}
  --rename_map='JSON'          观测重命名映射（字符串 JSON）
                               默认: 将 image→left_camera, image2→right_camera（适配 PI05）
  --output_dir=PATH            评估输出目录               默认: ${OUTPUT_DIR}
  --log_file=PATH              日志保存文件               默认: ${LOG_FILE}
  --dry-run                    仅打印命令不执行
  --help|-h                    打印帮助

示例：
  bash eval_libero.sh \
    --policy_path=/workspace/lerobot/model_save/pi05_libero_finetuned \
    --tasks=libero_spatial,libero_object \
    --n_episodes=10 --batch_size=1 --device=cuda
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --help|-h) print_help; exit 0 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --tasks=*) TASKS="${1#*=}"; shift ;;
    --batch_size=*) BATCH_SIZE="${1#*=}"; shift ;;
    --batch-size=*) BATCH_SIZE="${1#*=}"; shift ;;
    --n_episodes=*) N_EPISODES="${1#*=}"; shift ;;
    --n-episodes=*) N_EPISODES="${1#*=}"; shift ;;
    --policy_path=*) POLICY_PATH="${1#*=}"; shift ;;
    --policy-path=*) POLICY_PATH="${1#*=}"; shift ;;
    --n_action_steps=*) N_ACTION_STEPS="${1#*=}"; shift ;;
    --n-action-steps=*) N_ACTION_STEPS="${1#*=}"; shift ;;
    --device=*) DEVICE="${1#*=}"; shift ;;
    --max_parallel_tasks=*) MAX_PARALLEL_TASKS="${1#*=}"; shift ;;
    --max-parallel-tasks=*) MAX_PARALLEL_TASKS="${1#*=}"; shift ;;
    --rename_map=*) RENAME_MAP="${1#*=}"; shift ;;
    --rename-map=*) RENAME_MAP="${1#*=}"; shift ;;
    --output_dir=*) OUTPUT_DIR="${1#*=}"; shift ;;
    --output-dir=*) OUTPUT_DIR="${1#*=}"; shift ;;
    --log_file=*) LOG_FILE="${1#*=}"; shift ;;
    --log-file=*) LOG_FILE="${1#*=}"; shift ;;
    *) echo "❌ 未知参数: $1"; echo; print_help; exit 1 ;;
  esac
done

########################################
# 🔎 自检：策略目录与关键文件
########################################
if [[ ! -d "$POLICY_PATH" ]]; then
  echo "❌ 未找到策略目录: $POLICY_PATH"
  exit 1
fi

CONFIG_JSON="$(find "$POLICY_PATH" -maxdepth 1 -name 'config.json' | head -n1 || true)"
MODEL_ST="$(find "$POLICY_PATH" -maxdepth 1 -name 'model.safetensors' | head -n1 || true)"
if [[ -z "$CONFIG_JSON" || -z "$MODEL_ST" ]]; then
  echo "⚠️ 警告：策略目录中未发现 config.json 或 model.safetensors（继续执行，可能失败）"
fi

mkdir -p "$LOG_DIR" "$OUTPUT_DIR"

########################################
# 📣 任务概览
########################################
echo "=============================================="
echo "🎯 启动评估任务"
echo "🕒 时间戳: $TIMESTAMP"
echo "📁 输出目录: $OUTPUT_DIR"
echo "🧠 渲染: MUJOCO_GL=$MUJOCO_GL, PYOPENGL_PLATFORM=$PYOPENGL_PLATFORM"
echo "----------------------------------------------"
echo "任务列表: $TASKS"
echo "回合数:   $N_EPISODES"
echo "批大小:   $BATCH_SIZE"
echo "设备:     $DEVICE"
echo "并发数:   $MAX_PARALLEL_TASKS"
echo "策略目录: $POLICY_PATH"
echo "重命名映射: $RENAME_MAP"
echo "日志文件: $LOG_FILE"
echo "=============================================="
echo

########################################
# 🚀 组装与执行命令
########################################
# 选择已安装入口或模块入口
if command -v lerobot-eval >/dev/null 2>&1; then
  RUNNER=(lerobot-eval)
else
  RUNNER=(python -m lerobot.scripts.lerobot_eval)
fi

CMD=(
  "${RUNNER[@]}"
  --env.type=libero
  --env.task="$TASKS"
  --eval.batch_size="$BATCH_SIZE"
  --eval.n_episodes="$N_EPISODES"
  --policy.path="$POLICY_PATH"
  --policy.n_action_steps="$N_ACTION_STEPS"
  --policy.device="$DEVICE"
  --env.max_parallel_tasks="$MAX_PARALLEL_TASKS"
  --rename_map="$RENAME_MAP"
  --output_dir="$OUTPUT_DIR"
)

echo "👉 将要执行的命令："
printf '  %q' "${CMD[@]}"; echo

if [[ $DRY_RUN -eq 1 ]]; then
  echo "(dry-run) 仅打印命令，不执行。"
  exit 0
fi

# 确保日志目录存在
mkdir -p "$(dirname "$LOG_FILE")"

# 执行并保存日志
"${CMD[@]}" 2>&1 | tee -a "$LOG_FILE"
EXIT_CODE=${PIPESTATUS[0]}

if [[ $EXIT_CODE -ne 0 ]]; then
  echo "❌ 评估失败，退出码: $EXIT_CODE" | tee -a "$LOG_FILE"
  exit $EXIT_CODE
fi

echo
echo "=============================================="
echo "✅ 评估完成！"
echo "📂 结果目录: $OUTPUT_DIR"
echo "📝 日志文件: $LOG_FILE"
echo "=============================================="
