#!/usr/bin/env bash

set -euo pipefail

# 基础模型列表：每个模型都会分别跑 jsd 与 kl_mse
MODEL_PATHS=(
  "/models/deberta-v3-base"
  "/models/deberta-v3-large"
  "/models/t5-small"
  "/models/t5-base"
  "/models/t5-large"
)

LOSSES=("jsd" "kl_mse")
U_VALUES=(0 1 2 3 4 5 6 7 3 4 ) 

OUTPUT_DIR="/home/dev/deberta/out/base-model-lora"
PROJECT_DIR="/home/dev/deberta/train"
PYTHON_BIN="${PYTHON_BIN:-python}"
SLEEP_TIME=2

mkdir -p "$OUTPUT_DIR"
cd "$PROJECT_DIR" || exit 1

declare -a PIDS=()
declare -a JOB_LABELS=()

task_index=0

for model_path in "${MODEL_PATHS[@]}"; do
  model_name="$(basename "$model_path")"

  for loss in "${LOSSES[@]}"; do
    if (( task_index >= ${#U_VALUES[@]} )); then
      echo "任务数超过可用 u 数量（最多 ${#U_VALUES[@]} 个）" >&2
      exit 1
    fi

    u="${U_VALUES[$task_index]}"
    model_output_dir="$OUTPUT_DIR/$model_name"

    mkdir -p "$model_output_dir"

    echo "===== 开始执行第 $((task_index + 1)) 个任务: 模型=$model_name, loss=$loss, u=$u ====="

    "$PYTHON_BIN" -m lora.lora_train \
      --u "$u" \
      --lr 2e-4 \
      --loss "$loss" \
      --full-model "$model_path" \
      --output "$model_output_dir" \
      > /dev/null 2>&1 &

    PIDS+=("$!")
    JOB_LABELS+=("model=$model_name, loss=$loss, u=$u")

    task_index=$((task_index + 1))
    sleep "$SLEEP_TIME"
  done
done

FAILURES=0

for index in "${!PIDS[@]}"; do
  pid="${PIDS[$index]}"
  job_label="${JOB_LABELS[$index]}"

  if wait "$pid"; then
    echo "任务完成: $job_label"
  else
    echo "任务失败: $job_label" >&2
    FAILURES=$((FAILURES + 1))
  fi
done

if (( FAILURES > 0 )); then
  echo "共有 $FAILURES 个任务失败" >&2
  exit 1
fi

echo "全部任务完成。"
