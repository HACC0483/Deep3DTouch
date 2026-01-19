#!/usr/bin/env bash
# Benchmark Diffusion data pipeline throughput by sweeping num_workers/prefetch/backend.
# Outputs per-run logs and prints a summary of data_s median/avg.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TRAIN_SH="$SCRIPT_DIR/train_diffusion.sh"

GPU_NUM=1
# Accept optional --gpu_num and --runs (limit number of combinations)
START_INDEX=0
for arg in "$@"; do
  case $arg in
    --gpu_num=*) GPU_NUM="${arg#*=}";;
    --runs=*) MAX_RUNS="${arg#*=}";;
    --start=*) START_INDEX="${arg#*=}";;
    --help|-h)
      echo "Usage: $0 [--gpu_num=N] [--runs=K] [--start=OFFSET]"; exit 0;;
  esac
done

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR_BASE="$REPO_ROOT/outputs/benchmarks_${TIMESTAMP}"
mkdir -p "$OUT_DIR_BASE"

# Test grid (edit as needed)
WORKERS_LIST=(64 80 48)
PREFETCH_LIST=(6 4 8)
BACKENDS=(torchcodec pyav)

# Limit runs if specified
combinations=()
for w in "${WORKERS_LIST[@]}"; do
  for p in "${PREFETCH_LIST[@]}"; do
    for b in "${BACKENDS[@]}"; do
      combinations+=("$w,$p,$b")
    done
  done
done

start=${START_INDEX:-0}
end=${#combinations[@]}
if [[ -n "${MAX_RUNS:-}" ]]; then
  end=$((start + MAX_RUNS))
fi
if (( end > ${#combinations[@]} )); then end=${#combinations[@]}; fi
combinations=("${combinations[@]:$start:$((end-start))}")

# Helper to compute avg and median from list of numbers
avg_median() {
  if [[ $# -eq 0 ]]; then echo "nan nan"; return; fi
  local nums=("$@")
  local sum=0
  for n in "${nums[@]}"; do sum=$(awk -v a="$sum" -v b="$n" 'BEGIN{printf "%.6f", a+b}'); done
  local avg=$(awk -v s="$sum" -v c="${#nums[@]}" 'BEGIN{printf "%.6f", s/c}')
  IFS=$'\n' sorted=($(printf '%s\n' "${nums[@]}" | sort -n))
  local len=${#sorted[@]}
  if (( len % 2 == 1 )); then
    local med=${sorted[$((len/2))]}
  else
    local mid1=${sorted[$((len/2-1))]}
    local mid2=${sorted[$((len/2))]}
    local med=$(awk -v a="$mid1" -v b="$mid2" 'BEGIN{printf "%.6f", (a+b)/2}')
  fi
  echo "$avg $med"
}

printf "%-8s %-8s %-12s %-10s %-10s %-s\n" workers prefetch backend avg_data_s med_data_s log

run_idx=0
for combo in "${combinations[@]}"; do
  IFS=',' read -r w p b <<< "$combo"
  run_idx=$((run_idx+1))
  LOG_FILE="$OUT_DIR_BASE/run_${run_idx}_w${w}_p${p}_b${b}.log"
  export NUM_WORKERS="$w"
  export LERO_PREFETCH_FACTOR="$p"
  export DATASET_VIDEO_BACKEND="$b"
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_INTEROP_THREADS=1
  # Short run: enough to reach steady state (can be overridden via STEPS env)
  export STEPS=${STEPS:-1000} LOG_FREQ=${LOG_FREQ:-100} EVAL_FREQ=${EVAL_FREQ:-0} WANDB_ENABLE=${WANDB_ENABLE:-false}
  # Execute and tee log
  set +e
  bash "$TRAIN_SH" --gpu_num="$GPU_NUM" 2>&1 | tee "$LOG_FILE"
  status=${PIPESTATUS[0]}
  set -e
  # Extract data_s values
  # 解析 data_s，兼容 `data_s:0.466` 或 `data_s: 0.466`
  mapfile -t vals < <(grep -oE 'data_s:[[:space:]]*[0-9.]+' "$LOG_FILE" | awk -F':' '{print $2}')
  # Drop first 5 samples as warmup if enough
  if (( ${#vals[@]} > 10 )); then
    vals=("${vals[@]:5}")
  fi
  read -r avg med < <(avg_median "${vals[@]}" ) || true
  printf "%-8s %-8s %-12s %-10s %-10s %-s\n" "$w" "$p" "$b" "${avg:-nan}" "${med:-nan}" "$LOG_FILE"
  # If a run failed, continue to next
  if [[ "$status" -ne 0 ]]; then
    echo "WARN: run $run_idx failed with status $status" >&2
  fi
  # small cooldown to reduce interference
  sleep 3
done
