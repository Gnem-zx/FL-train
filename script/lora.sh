#!/usr/bin/env bash

# 说明：
# 1. 训练脚本位置：/home/dev/deberta/train/lora/lora_train.py
# 2. 启动方式：python -m lora.lora_train --lr xxx --u xxx
# 3. 要求 u 只能从 0~7 中取，且每个 u 只能使用一次
# 4. 因此最多只能并发 8 个任务

# =========================
# 🔥 强制设置 UTF-8 编码（新增：保证日志为 UTF-8）
# =========================
export LANG=zh_CN.UTF-8
export LC_ALL=zh_CN.UTF-8

set -euo pipefail

# =========================
# 基础配置
# =========================
PROJECT_DIR="/home/dev/deberta/train"
PYTHON_BIN="${PYTHON_BIN:-python}"
ENV_PATH="/home/dev/env"

# 指定学习率范围：1e-6 至于9e-5，21个
LEARNING_RATES=(1e-6 2e-6 3e-6 4e-6 5e-6 6e-6 7e-6 8e-6
                9e-6 1e-5  1.5e-5 2e-5 2.5e-5  3e-5 3.5e-5  4e-5
                5e-5 6e-5 7e-5 8e-5 9e-5 )
#LEARNING_RATES=(1e-6 2e-6  )

# 默认 GPU 候选编号：同一时刻每个 u 只能被一个任务占用
U_CANDIDATES=(  1 2 3 4 5 6 7 )

# 日志目录
LOG_DIR="/home/dev/deberta/logs/lora"
mkdir -p "$LOG_DIR"

# =========================
# 环境检查
# =========================
if [[ ! -d "$PROJECT_DIR" ]]; then
  echo "未找到训练目录: $PROJECT_DIR" >&2
  exit 1
fi

if [[ ! -d "$ENV_PATH" ]]; then
  echo "未找到 conda 环境目录: $ENV_PATH" >&2
  exit 1
fi

if (( ${#LEARNING_RATES[@]} == 0 )); then
  echo "学习率列表为空" >&2
  exit 1
fi

if (( ${#U_CANDIDATES[@]} == 0 )); then
  echo "可用的 u 列表为空" >&2
  exit 1
fi

# =========================
# 激活 conda 环境
# =========================
if [[ -f /opt/conda/etc/profile.d/conda.sh ]]; then
  source /opt/conda/etc/profile.d/conda.sh
  conda activate "$ENV_PATH"
elif [[ -f /opt/conda/bin/activate ]]; then
  source /opt/conda/bin/activate "$ENV_PATH"
else
  echo "未找到 conda 激活脚本" >&2
  exit 1
fi

# 切换到项目根目录，保证 python -m lora.lora_train 可用
cd "$PROJECT_DIR"

# 随机打乱 u（只打乱一次，后续回收后继续复用）
if command -v shuf >/dev/null 2>&1; then
  mapfile -t SELECTED_U < <(printf '%s\n' "${U_CANDIDATES[@]}" | shuf)
else
  SELECTED_U=("${U_CANDIDATES[@]}")
fi

declare -a AVAILABLE_U=("${SELECTED_U[@]}")
declare -a ACTIVE_PIDS=()
declare -a ACTIVE_US=()
declare -a ACTIVE_LABELS=()

FAILURES=0
TOTAL_JOBS=${#LEARNING_RATES[@]}
NEXT_JOB_INDEX=0

launch_one_job() {
  local lr="$1"
  local u="$2"
  local log_file="$LOG_DIR/lora_lr_${lr}_u_${u}.log"
  local job_label="lr=$lr, u=$u, log=$log_file"

  echo "启动任务: $job_label"

  (
    set -euo pipefail
    cd /home/dev/deberta/train
    "$PYTHON_BIN" -m lora.lora_train --lr "$lr" --u "$u" >"$log_file" 2>&1
  ) &

  ACTIVE_PIDS+=("$!")
  ACTIVE_US+=("$u")
  ACTIVE_LABELS+=("$job_label")
}

reap_finished_jobs() {
  # 返回码：
  #   0 -> 本轮至少回收了 1 个已完成任务
  #   1 -> 本轮没有发现已完成任务
  local found_finished=1

  for idx in "${!ACTIVE_PIDS[@]}"; do
    local pid="${ACTIVE_PIDS[$idx]}"
    if kill -0 "$pid" 2>/dev/null; then
      continue
    fi

    found_finished=0
    local u="${ACTIVE_US[$idx]}"
    local job_label="${ACTIVE_LABELS[$idx]}"

    if wait "$pid"; then
      echo "任务完成: $job_label"
    else
      echo "任务失败: $job_label" >&2
      FAILURES=$((FAILURES + 1))
    fi

    # 任务结束后把对应 u 放回可用池。
    AVAILABLE_U+=("$u")

    unset 'ACTIVE_PIDS[idx]'
    unset 'ACTIVE_US[idx]'
    unset 'ACTIVE_LABELS[idx]'

    # 任务结束后等待显存释放，再把 u 放回可用池
    echo "等待显存释放（5秒）..."
    sleep 5

  done

  # 压缩数组索引，避免 unset 后出现空洞。
  ACTIVE_PIDS=("${ACTIVE_PIDS[@]}")
  ACTIVE_US=("${ACTIVE_US[@]}")
  ACTIVE_LABELS=("${ACTIVE_LABELS[@]}")

  return "$found_finished"
}

cleanup_children() {
  # 收到中断信号时，主动终止当前脚本拉起的训练子进程。
  if (( ${#ACTIVE_PIDS[@]} > 0 )); then
    echo "收到中断信号，正在终止 ${#ACTIVE_PIDS[@]} 个运行中的任务..." >&2
    for pid in "${ACTIVE_PIDS[@]}"; do
      kill "$pid" 2>/dev/null || true
    done
  fi
}

trap cleanup_children INT TERM

echo "当前工作目录: $(pwd)"
echo "Python 路径: $(command -v "$PYTHON_BIN" || true)"
echo "开始队列调度训练..."
echo "总任务数: $TOTAL_JOBS"
echo "并发上限(可用 u 数): ${#SELECTED_U[@]}"

while (( NEXT_JOB_INDEX < TOTAL_JOBS || ${#ACTIVE_PIDS[@]} > 0 )); do
  # 只要还有空闲 u，就持续提交新任务。
  while (( NEXT_JOB_INDEX < TOTAL_JOBS && ${#AVAILABLE_U[@]} > 0 )); do
    lr="${LEARNING_RATES[$NEXT_JOB_INDEX]}"
    u="${AVAILABLE_U[0]}"

    # 取出一个空闲 u。
    AVAILABLE_U=("${AVAILABLE_U[@]:1}")

    launch_one_job "$lr" "$u"
    NEXT_JOB_INDEX=$((NEXT_JOB_INDEX + 1))
    sleep 2
  done

  # 没有空闲 u 时等待；有任务结束则回收资源后继续提交。
  if (( ${#ACTIVE_PIDS[@]} > 0 )); then
    if ! reap_finished_jobs; then
      sleep 3
    fi
  fi
done

if (( FAILURES > 0 )); then
  echo "共有 $FAILURES 个任务失败" >&2
  exit 1
fi

echo "全部任务完成。"