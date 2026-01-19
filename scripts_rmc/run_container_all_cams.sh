#!/usr/bin/env bash
set -euo pipefail

# run_container_all_cams.sh
# 说明: 根据主机上存在的 /dev/video* 设备、可选串口与 USB，总线，自动生成并启动包含所有摄像头的容器。
# 用法示例:
#   bash scripts_rmc/run_container_all_cams.sh \
#       --image lerobot_pi05:latest \
#       --name lerobot_rmc \
#       --model-dir /workspace/lerobot/model_save/pi05_libero_finetuned \
#       --robot-ip 192.168.0.18
# 可选环境变量:
#   USE_USB=1          挂载 /dev/bus/usb 以支持 RealSense 等设备
#   INCLUDE_SERIAL=1   自动添加 /dev/ttyUSB* /dev/ttyACM* 并加 dialout 组
#   EXTRA_VIDEO='0 2 4' 仅使用指定序号列表(否则自动枚举全部)
#   DRY_RUN=1          仅打印 docker 命令不执行

IMAGE="lerobot_pi05:latest"
NAME="lerobot_rmc"
ROBOT_IP="127.0.0.1"
MODEL_DIR="/workspace/lerobot/model_save/pi05_libero_finetuned"

# 自动检测仓库根目录（脚本所在目录的上一级）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
HOST_WORKSPACE="$(cd "${SCRIPT_DIR}/.." && pwd -P)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image) IMAGE="$2"; shift 2;;
    --name) NAME="$2"; shift 2;;
    --robot-ip) ROBOT_IP="$2"; shift 2;;
    --model-dir) MODEL_DIR="$2"; shift 2;;
    *) echo "[WARN] 未识别参数: $1"; shift;;
  esac
done

# 收集视频设备
if [[ -n "${EXTRA_VIDEO:-}" ]]; then
  VIDEO_LIST=()
  for n in ${EXTRA_VIDEO}; do
    if [[ -e /dev/video${n} ]]; then
      VIDEO_LIST+=("/dev/video${n}")
    else
      echo "[WARN] /dev/video${n} 不存在, 跳过"
    fi
  done
else
  VIDEO_LIST=(/dev/video*)
fi

# 去除不存在/通配导致的空项
VIDEO_LIST=("${VIDEO_LIST[@]}" )

# 串口设备
SERIAL_DEVICES=()
if [[ "${INCLUDE_SERIAL:-0}" == "1" ]]; then
  for d in /dev/ttyUSB* /dev/ttyACM*; do
    [[ -e "$d" ]] && SERIAL_DEVICES+=("$d")
  done
fi

RUN_ARGS=(
  docker run -dit
  --name "${NAME}"
  --gpus all
  --network host
  --ipc=host
  --shm-size=32g
  --restart unless-stopped
  -v "${HOST_WORKSPACE}:/workspace/lerobot"
  -v /data:/data
  -v /ssd_cach:/ssd_cach
  --group-add video
  -v /run/udev:/run/udev:ro
  --device-cgroup-rule 'c 81:* rmw'
)

# 视频设备映射
for dev in "${VIDEO_LIST[@]}"; do
  [[ -e "$dev" ]] && RUN_ARGS+=("--device=${dev}")
done

# 串口映射
if [[ ${#SERIAL_DEVICES[@]} -gt 0 ]]; then
  RUN_ARGS+=(--group-add dialout)
  RUN_ARGS+=(--device-cgroup-rule 'c 188:* rmw' --device-cgroup-rule 'c 166:* rmw')
  for sd in "${SERIAL_DEVICES[@]}"; do
    RUN_ARGS+=("--device=${sd}")
  done
fi

# USB 总线 (RealSense 等)
if [[ "${USE_USB:-0}" == "1" ]]; then
  RUN_ARGS+=( -v /dev/bus/usb:/dev/bus/usb )
fi

RUN_ARGS+=("${IMAGE}")

CMD_LINE="${RUN_ARGS[*]}"

echo "[INFO] 将启动容器: ${NAME}"
echo "[INFO] 使用镜像: ${IMAGE}"
echo "[INFO] 视频设备: ${VIDEO_LIST[*]}"
[[ ${#SERIAL_DEVICES[@]} -gt 0 ]] && echo "[INFO] 串口设备: ${SERIAL_DEVICES[*]}"
[[ "${USE_USB:-0}" == "1" ]] && echo "[INFO] 已启用 USB 总线挂载"

echo "[INFO] docker 命令:"
echo "${CMD_LINE}" | sed 's/ -/\n  -/g'

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "[DRY_RUN] 不执行 docker run"
  exit 0
fi

# 移除旧容器
if docker ps -a --format '{{.Names}}' | grep -q "^${NAME}$"; then
  echo "[INFO] 移除旧容器 ${NAME}"; docker rm -f "${NAME}" >/dev/null 2>&1 || true
fi

# 执行（务必用双引号保持包含空格的参数为单个元素）
"${RUN_ARGS[@]}"

echo "[INFO] 容器启动完成，可进入: docker exec -it ${NAME} bash"
