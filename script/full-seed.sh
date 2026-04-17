#!/usr/bin/env bash

set -euo pipefail

# ==============================================================================
# full-seed.sh
# 作用：
# 1) 自动生成 40 个 full 训练任务（5 模型 * 2 seed * 2 学习率 * 2 loss）
# 2) 使用“消息队列”式调度：
#    - GPU 编号 0~7
#    - 每张卡最多同时跑 3 个任务
#    - 每次启动新任务后间隔 2 秒
# 3) 每个任务都会将日志写入独立文件，便于排查问题
#
# 保存目录规则：
#   /home/dev/deberta/out/{model}/full_{seed}
# 例如：
#   /home/dev/deberta/out/t5-small/full_200
#
# 运行方式：
#   bash /home/dev/deberta/script/full-seed.sh
# ==============================================================================

# -----------------------------
# 1. 实验网格配置
# -----------------------------
MODEL_PATHS=(
#   "/models/deberta-v3-base"
  # "/models/deberta-v3-large"
  "/models/t5-small"
  # "/models/t5-base"
  # "/models/t5-large"
)

SEEDS=( 42)
LEARNING_RATES=(8e-6 1e-5)
LOSSES=("jsd" "kl_mse")

# -----------------------------
# 2. 运行环境配置
# -----------------------------
PROJECT_DIR="/home/dev/deberta/train" 
CONFIG_PATH="/home/dev/deberta/train/full/full.json"
BASE_OUTPUT_DIR="/home/dev/deberta/out-seed-full" 
LOG_DIR="/home/dev/deberta/logs/full/seed-grid"

ENV_PATH="/home/dev/env"
PYTHON_BIN="${PYTHON_BIN:-python}"

GPU_IDS=( 4 5 6 7  )
MAX_TASKS_PER_GPU=1 # 每张卡同时运行的最大任务数，根据实际显存情况调整
START_INTERVAL_SECONDS=2 # 每次启动新任务后等待的秒数，避免瞬时拉起过多进程
POLL_INTERVAL_SECONDS=3 # 在没有可回收任务时，等待的秒数后再轮询

mkdir -p "$LOG_DIR"

# -----------------------------
# 3. 基础校验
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
# 4. 激活 conda 环境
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

# 切到 train 目录，保证 python -m full.full_train 可导入
cd "$PROJECT_DIR"

# -----------------------------
# 5. 构建“待执行任务队列”
# -----------------------------
declare -a QUEUE_MODEL_PATHS=() 
declare -a QUEUE_MODEL_NAMES=() 
declare -a QUEUE_SEEDS=() 
declare -a QUEUE_LRS=() 
declare -a QUEUE_LOSSES=()
declare -a QUEUE_OUTPUT_DIRS=()
declare -a QUEUE_LOG_FILES=()

for model_path in "${MODEL_PATHS[@]}"; do
  model_name="$(basename "$model_path")"
  for seed in "${SEEDS[@]}"; do
    for lr in "${LEARNING_RATES[@]}"; do
      for loss in "${LOSSES[@]}"; do
        output_dir="$BASE_OUTPUT_DIR/$model_name/full_${seed}"
        log_file="$LOG_DIR/full_${model_name}_seed_${seed}_lr_${lr}_loss_${loss}.log"

        QUEUE_MODEL_PATHS+=("$model_path")
        QUEUE_MODEL_NAMES+=("$model_name")
        QUEUE_SEEDS+=("$seed")
        QUEUE_LRS+=("$lr")
        QUEUE_LOSSES+=("$loss")
        QUEUE_OUTPUT_DIRS+=("$output_dir")
        QUEUE_LOG_FILES+=("$log_file")
      done
    done
  done
done

TOTAL_JOBS=${#QUEUE_MODEL_PATHS[@]}
if (( TOTAL_JOBS != 40 )); then
  echo "警告：当前任务数为 $TOTAL_JOBS，预期为 40（请检查实验网格配置）" >&2
fi

# -----------------------------
# 6. 调度状态变量
# -----------------------------
# 每张卡当前运行任务数，索引就是 GPU 编号
declare -a GPU_RUNNING_COUNTS=()
for gpu in "${GPU_IDS[@]}"; do
  GPU_RUNNING_COUNTS[$gpu]=0
done

# 活动任务信息（运行中的任务）
declare -a ACTIVE_PIDS=()
declare -a ACTIVE_GPUS=()
declare -a ACTIVE_LABELS=()
declare -a ACTIVE_LOGS=()

NEXT_JOB_INDEX=0
FINISHED_JOBS=0
FAILURES=0

# -----------------------------
# 7. 工具函数：找空闲 GPU 槽位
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
# 8. 工具函数：启动一个任务
# -----------------------------
launch_one_job() {
  local job_idx="$1"
  local gpu="$2"

  local model_path="${QUEUE_MODEL_PATHS[$job_idx]}"
  local model_name="${QUEUE_MODEL_NAMES[$job_idx]}"
  local seed="${QUEUE_SEEDS[$job_idx]}"
  local lr="${QUEUE_LRS[$job_idx]}"
  local loss="${QUEUE_LOSSES[$job_idx]}"
  local output_dir="${QUEUE_OUTPUT_DIRS[$job_idx]}"
  local log_file="${QUEUE_LOG_FILES[$job_idx]}"

  # 标签用于控制台输出，便于观察队列执行进度
  local label="[$((job_idx + 1))/$TOTAL_JOBS] model=$model_name seed=$seed lr=$lr loss=$loss gpu=$gpu"

  mkdir -p "$output_dir"

  echo "启动任务: $label"
  echo "日志文件: $log_file"

  (
    set -euo pipefail
    cd "$PROJECT_DIR"
    "$PYTHON_BIN" -m full.full_train \
      --config "$CONFIG_PATH" \
      --model_name "$model_path" \
      --output_dir "$output_dir" \
      --seed "$seed" \
      --lr "$lr" \
      --loss "$loss" \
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
# 9. 工具函数：回收已结束任务
# -----------------------------
reap_finished_jobs() {
  # 返回码约定：
  # 0 -> 本轮至少回收了 1 个任务
  # 1 -> 本轮没有可回收任务
  local found_finished=1
  local idx

  for idx in "${!ACTIVE_PIDS[@]}"; do
    local pid="${ACTIVE_PIDS[$idx]}"

    # 进程还在运行则跳过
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

  # unset 会产生数组空洞，压缩后便于后续遍历
  ACTIVE_PIDS=("${ACTIVE_PIDS[@]}")
  ACTIVE_GPUS=("${ACTIVE_GPUS[@]}")
  ACTIVE_LABELS=("${ACTIVE_LABELS[@]}")
  ACTIVE_LOGS=("${ACTIVE_LOGS[@]}")

  return "$found_finished"
}

# -----------------------------
# 10. 异常中断时清理子进程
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
# 11. 调度主循环（消息队列风格）
# -----------------------------
echo "当前工作目录: $(pwd)"
echo "Python 路径: $(command -v "$PYTHON_BIN" || true)"
echo "总任务数: $TOTAL_JOBS"
echo "GPU 列表: ${GPU_IDS[*]}"
echo "每张卡并发上限: $MAX_TASKS_PER_GPU"
echo "启动间隔: ${START_INTERVAL_SECONDS}s"
echo "日志目录: $LOG_DIR"

while (( NEXT_JOB_INDEX < TOTAL_JOBS || ${#ACTIVE_PIDS[@]} > 0 )); do
  # 只要还有任务并且有空闲 GPU 槽位，就持续提交任务
  while (( NEXT_JOB_INDEX < TOTAL_JOBS )); do
    if gpu="$(find_available_gpu)"; then
      launch_one_job "$NEXT_JOB_INDEX" "$gpu"
      NEXT_JOB_INDEX=$((NEXT_JOB_INDEX + 1))

      # 控制启动节奏，避免瞬时拉起过多进程
      sleep "$START_INTERVAL_SECONDS"
    else
      # 没有空闲槽位，跳出内层循环，进入回收阶段
      break
    fi
  done

  # 尝试回收已结束任务；如果没有任务结束则等待后再轮询
  if (( ${#ACTIVE_PIDS[@]} > 0 )); then
    if ! reap_finished_jobs; then
      sleep "$POLL_INTERVAL_SECONDS"
    fi
  fi
done

# -----------------------------
# 12. 汇总结果
# -----------------------------
if (( FAILURES > 0 )); then
  echo "全部任务结束，但有 $FAILURES 个任务失败" >&2
  exit 1
fi

echo "全部任务完成：共 $TOTAL_JOBS 个实验，成功 $FINISHED_JOBS 个，失败 0 个。"
