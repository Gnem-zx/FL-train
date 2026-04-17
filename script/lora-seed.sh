#!/usr/bin/env bash

set -euo pipefail

# ==============================================================================
# lora-seed.sh
# 作用：
# 1) 自动从给定目录递归发现 full 第一阶段产出的 best_model
# 2) 为每个 best_model 生成 LoRA 第二阶段任务：loss(2) * seed(3)
# 3) 多卡调度：每张卡限制并发任务数，且每次启动任务后等待 2s
#
# 运行方式：
# 1. 默认扫描 /home/dev/deberta/out-seed-full 下所有模型
#    bash /home/dev/deberta/script/lora-seed.sh
# 2. 指定一个或多个扫描目录（如只扫 t5-base）
#    bash /home/dev/deberta/script/lora-seed.sh /home/dev/deberta/out-seed-full/t5-base
#    bash /home/dev/deberta/script/lora-seed.sh /home/dev/deberta/out-seed-full/t5-base /home/dev/deberta/out-seed-full/t5-large
# ==============================================================================

# -----------------------------
# 1. 训练网格配置（第二阶段仅改 loss + seed）
# -----------------------------
LOSSES=("jsd" "kl_mse")
SEEDS=( 42 200 500)

# -----------------------------
# 2. 路径与环境配置
# -----------------------------
PROJECT_DIR="/home/dev/deberta/train"
CONFIG_PATH="/home/dev/deberta/train/lora/lora.json"
BASE_OUTPUT_DIR="/home/dev/deberta/out-seed-lora"
LOG_DIR="/home/dev/deberta/logs/lora/seed-grid"

DEFAULT_SEARCH_DIRS=("/home/dev/deberta/out-seed-full")

ENV_PATH="/home/dev/env"
PYTHON_BIN="${PYTHON_BIN:-python}"

# -----------------------------
# 3. 调度配置
# -----------------------------
GPU_IDS=(0 1 2 3 4  5  6  7  )
MAX_TASKS_PER_GPU=1 # 每张卡同时运行的任务数上限（根据显存和模型大小调整）
START_INTERVAL_SECONDS=2 # 每次启动新任务后等待的秒数，避免过快启动导致的资源竞争
POLL_INTERVAL_SECONDS=3 # 没有空闲 GPU 时，等待的秒数后再次检查

mkdir -p "$LOG_DIR"

# -----------------------------
# 4. 基础校验
# -----------------------------
if [[ ! -d "$PROJECT_DIR" ]]; then
  echo "未找到训练目录: $PROJECT_DIR" >&2
  exit 1
fi

if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "未找到配置文件: $CONFIG_PATH" >&2
  exit 1
fi

if [[ ! -d "$ENV_PATH" ]]; then
  echo "未找到 conda 环境目录: $ENV_PATH" >&2
  exit 1
fi

# -----------------------------
# 5. 激活 conda 环境
# -----------------------------
if [[ -f /opt/conda/etc/profile.d/conda.sh ]]; then
  # 兼容较新的 conda 初始化方式
  source /opt/conda/etc/profile.d/conda.sh
  conda activate "$ENV_PATH"
elif [[ -f /opt/conda/bin/activate ]]; then
  # 兼容较旧的 conda 初始化方式
  source /opt/conda/bin/activate "$ENV_PATH"
else
  echo "未找到 conda 激活脚本" >&2
  exit 1
fi

cd "$PROJECT_DIR"

# -----------------------------
# 6. 解析扫描目录 + 自动发现 best_model
# -----------------------------
declare -a SEARCH_DIRS=()
if (( $# > 0 )); then
  SEARCH_DIRS=("$@")
else
  SEARCH_DIRS=("${DEFAULT_SEARCH_DIRS[@]}")
fi

declare -a DISCOVERED_BEST_MODELS=()
declare -A SEEN_BEST_MODELS=()

for search_dir in "${SEARCH_DIRS[@]}"; do
  if [[ ! -d "$search_dir" ]]; then
    echo "警告：扫描目录不存在，跳过: $search_dir" >&2
    continue
  fi

  while IFS= read -r best_model_path; do
    [[ -n "$best_model_path" ]] || continue
    if [[ -z "${SEEN_BEST_MODELS[$best_model_path]:-}" ]]; then
      SEEN_BEST_MODELS[$best_model_path]=1
      DISCOVERED_BEST_MODELS+=("$best_model_path")
    fi
  done < <(find "$search_dir" -type d -name best_model | sort)
done

if (( ${#DISCOVERED_BEST_MODELS[@]} == 0 )); then
  echo "未找到任何 best_model，请检查扫描目录: ${SEARCH_DIRS[*]}" >&2
  exit 1
fi

echo "扫描目录: ${SEARCH_DIRS[*]}"
echo "发现第一阶段 best_model 数量: ${#DISCOVERED_BEST_MODELS[@]}"

# -----------------------------
# 7. 构建任务队列
# -----------------------------
declare -a QUEUE_BASE_MODELS=()
declare -a QUEUE_MODEL_NAMES=()
declare -a QUEUE_STAGE1_TAGS=()
declare -a QUEUE_SEEDS=()
declare -a QUEUE_LOSSES=()
declare -a QUEUE_OUTPUT_DIRS=()
declare -a QUEUE_LOG_FILES=()

for base_model_path in "${DISCOVERED_BEST_MODELS[@]}"; do
  # 目录结构示例：.../out-seed-full/t5-base/full_42/full_train_xxx/best_model
  stage1_run_dir="$(dirname "$base_model_path")"         # full_train_xxx
  stage1_seed_dir="$(dirname "$stage1_run_dir")"         # full_42
  model_dir="$(dirname "$stage1_seed_dir")"              # t5-base

  stage1_run_name="$(basename "$stage1_run_dir")"
  stage1_seed_name="$(basename "$stage1_seed_dir")"
  model_name="$(basename "$model_dir")"

  stage1_tag="${stage1_seed_name}_${stage1_run_name}"

  for seed in "${SEEDS[@]}"; do
    for loss in "${LOSSES[@]}"; do
      output_dir="$BASE_OUTPUT_DIR/$model_name/lora_${seed}"
      log_file="$LOG_DIR/lora_${model_name}_${stage1_tag}_seed_${seed}_loss_${loss}.log"

      QUEUE_BASE_MODELS+=("$base_model_path")
      QUEUE_MODEL_NAMES+=("$model_name")
      QUEUE_STAGE1_TAGS+=("$stage1_tag")
      QUEUE_SEEDS+=("$seed")
      QUEUE_LOSSES+=("$loss")
      QUEUE_OUTPUT_DIRS+=("$output_dir")
      QUEUE_LOG_FILES+=("$log_file")
    done
  done
done

TOTAL_JOBS=${#QUEUE_BASE_MODELS[@]}
echo "总任务数: $TOTAL_JOBS (= best_model ${#DISCOVERED_BEST_MODELS[@]} * loss ${#LOSSES[@]} * seed ${#SEEDS[@]})"

# -----------------------------
# 8. 调度状态变量
# -----------------------------
declare -a GPU_RUNNING_COUNTS=()
for gpu in "${GPU_IDS[@]}"; do
  GPU_RUNNING_COUNTS[$gpu]=0
done

declare -a ACTIVE_PIDS=()
declare -a ACTIVE_GPUS=()
declare -a ACTIVE_LABELS=()
declare -a ACTIVE_LOGS=()

NEXT_JOB_INDEX=0
FINISHED_JOBS=0
FAILURES=0

# -----------------------------
# 9. 工具函数：找空闲 GPU
# -----------------------------
find_available_gpu() {
  local gpu
  for gpu in "${GPU_IDS[@]}"; do
    local running="${GPU_RUNNING_COUNTS[$gpu]:-0}"
    if (( running < MAX_TASKS_PER_GPU )); then
      echo "$gpu"
      return 0
    fi
  done
  return 1
}

# -----------------------------
# 10. 工具函数：启动任务
# -----------------------------
launch_one_job() {
  local job_idx="$1"
  local gpu="$2"

  local base_model_path="${QUEUE_BASE_MODELS[$job_idx]}"
  local model_name="${QUEUE_MODEL_NAMES[$job_idx]}"
  local stage1_tag="${QUEUE_STAGE1_TAGS[$job_idx]}"
  local seed="${QUEUE_SEEDS[$job_idx]}"
  local loss="${QUEUE_LOSSES[$job_idx]}"
  local output_dir="${QUEUE_OUTPUT_DIRS[$job_idx]}"
  local log_file="${QUEUE_LOG_FILES[$job_idx]}"

  local label="[$((job_idx + 1))/$TOTAL_JOBS] model=$model_name stage1=$stage1_tag seed=$seed loss=$loss gpu=$gpu"

  mkdir -p "$output_dir"

  echo "启动任务: $label"
  echo "基础模型: $base_model_path"
  echo "输出目录: $output_dir"
  echo "日志文件: $log_file"

  (
    set -euo pipefail
    cd "$PROJECT_DIR"
    "$PYTHON_BIN" -m lora.lora_train \
      --config "$CONFIG_PATH" \
      --full-model "$base_model_path" \
      --output "$output_dir" \
      --loss "$loss" \
      --seed "$seed" \
      --u "$gpu" \
      >"$log_file" 2>&1
  ) &

  local pid="$!"

  ACTIVE_PIDS+=("$pid")
  ACTIVE_GPUS+=("$gpu")
  ACTIVE_LABELS+=("$label")
  ACTIVE_LOGS+=("$log_file")

  GPU_RUNNING_COUNTS[$gpu]=$((GPU_RUNNING_COUNTS[$gpu] + 1))
}

# -----------------------------
# 11. 工具函数：回收已结束任务
# -----------------------------
reap_finished_jobs() {
  local found_finished=1
  local idx

  for idx in "${!ACTIVE_PIDS[@]}"; do
    local pid="${ACTIVE_PIDS[$idx]}"

    if kill -0 "$pid" 2>/dev/null; then
      continue
    fi

    found_finished=0

    local gpu="${ACTIVE_GPUS[$idx]}"
    local label="${ACTIVE_LABELS[$idx]}"
    local log_file="${ACTIVE_LOGS[$idx]}"

    if wait "$pid"; then
      echo "任务完成: $label"
    else
      echo "任务失败: $label" >&2
      echo "失败日志: $log_file" >&2
      FAILURES=$((FAILURES + 1))
    fi

    GPU_RUNNING_COUNTS[$gpu]=$((GPU_RUNNING_COUNTS[$gpu] - 1))
    FINISHED_JOBS=$((FINISHED_JOBS + 1))

    unset 'ACTIVE_PIDS[idx]'
    unset 'ACTIVE_GPUS[idx]'
    unset 'ACTIVE_LABELS[idx]'
    unset 'ACTIVE_LOGS[idx]'
  done

  ACTIVE_PIDS=("${ACTIVE_PIDS[@]}")
  ACTIVE_GPUS=("${ACTIVE_GPUS[@]}")
  ACTIVE_LABELS=("${ACTIVE_LABELS[@]}")
  ACTIVE_LOGS=("${ACTIVE_LOGS[@]}")

  return "$found_finished"
}

# -----------------------------
# 12. 中断时清理
# -----------------------------
cleanup_children() {
  if (( ${#ACTIVE_PIDS[@]} > 0 )); then
    echo "收到中断信号，正在终止 ${#ACTIVE_PIDS[@]} 个运行中的任务..." >&2
    local pid
    for pid in "${ACTIVE_PIDS[@]}"; do
      kill "$pid" 2>/dev/null || true
    done
  fi
}

trap cleanup_children INT TERM

# -----------------------------
# 13. 调度主循环
# -----------------------------
echo "当前工作目录: $(pwd)"
echo "Python 路径: $(command -v "$PYTHON_BIN" || true)"
echo "GPU 列表: ${GPU_IDS[*]}"
echo "每张卡并发上限: $MAX_TASKS_PER_GPU"
echo "启动间隔: ${START_INTERVAL_SECONDS}s"
echo "日志目录: $LOG_DIR"

while (( NEXT_JOB_INDEX < TOTAL_JOBS || ${#ACTIVE_PIDS[@]} > 0 )); do
  while (( NEXT_JOB_INDEX < TOTAL_JOBS )); do
    if gpu="$(find_available_gpu)"; then
      launch_one_job "$NEXT_JOB_INDEX" "$gpu"
      NEXT_JOB_INDEX=$((NEXT_JOB_INDEX + 1))
      sleep "$START_INTERVAL_SECONDS"
    else
      break
    fi
  done

  if (( ${#ACTIVE_PIDS[@]} > 0 )); then
    if ! reap_finished_jobs; then
      sleep "$POLL_INTERVAL_SECONDS"
    fi
  fi
done

# -----------------------------
# 14. 汇总
# -----------------------------
if (( FAILURES > 0 )); then
  echo "全部任务结束，但有 $FAILURES 个任务失败" >&2
  exit 1
fi

echo "全部任务完成：共 $TOTAL_JOBS 个实验，成功 $FINISHED_JOBS 个，失败 0 个。"
