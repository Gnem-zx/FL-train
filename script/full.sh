#!/usr/bin/env bash

# 用法：
# bash /home/dev/deberta/script/full.sh
#
# 说明：
# 1. 训练脚本位置：/home/dev/deberta/train/full/full_train.py
# 2. 启动方式：python -m full.full_train --lr xxx --u xxx
# 3. 要求 u 只能从 0~7 中取，且每个 u 只能使用一次
# 4. 因此最多只能并发 8 个任务

set -euo pipefail

# =========================
# 基础配置
# =========================
PROJECT_DIR="/home/dev/deberta/train"
PYTHON_BIN="${PYTHON_BIN:-python}"
ENV_PATH="/home/dev/env"

# 指定学习率范围：1e-6 至于9e-5，21个
LEARNING_RATES=(1e-6 2e-6 3e-6 4e-6 5e-6 6e-6 7e-6 8e-6 9e-6 1e-5  1.5e-5 2e-5 2.5e-5  3e-5 3.5e-5  4e-5 5e-5 6e-5 7e-5 8e-5 9e-5 )

# 默认 GPU 候选编号： 一次训练4G，可以同时训练21次
U_CANDIDATES=( 3 4 5 6 7  3 4 5 6 7  3 4 5 6 7  0 1 2  0 1 2)

# 日志目录
LOG_DIR="/home/dev/deberta/logs/full"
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

if (( ${#LEARNING_RATES[@]} > ${#U_CANDIDATES[@]} )); then
  echo "学习率数量为 ${#LEARNING_RATES[@]}，但可用的唯一 u 只有 ${#U_CANDIDATES[@]} 个，无法保证 u 不重复" >&2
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

# 切换到项目根目录，保证 python -m full.full_train 可用
cd "$PROJECT_DIR"

# 随机打乱 u
if command -v shuf >/dev/null 2>&1; then
  mapfile -t SELECTED_U < <(printf '%s\n' "${U_CANDIDATES[@]}" | shuf | head -n "${#LEARNING_RATES[@]}")
else
  SELECTED_U=("${U_CANDIDATES[@]:0:${#LEARNING_RATES[@]}}")
fi

declare -a PIDS=()
declare -a JOB_LABELS=()

echo "当前工作目录: $(pwd)"
echo "Python 路径: $(command -v "$PYTHON_BIN" || true)"
echo "开始并发训练..."

for index in "${!LEARNING_RATES[@]}"; do
  lr="${LEARNING_RATES[$index]}"
  u="${SELECTED_U[$index]}"
  log_file="$LOG_DIR/full_lr_${lr}_u_${u}.log"

  echo "启动任务: lr=$lr, u=$u, log=$log_file"

  (
    set -euo pipefail
    cd /home/dev/deberta/train

    "$PYTHON_BIN" -m full.full_train   --lr "$lr" --u "$u" >"$log_file" 2>&1
  ) &

  PIDS+=("$!")
  JOB_LABELS+=("lr=$lr, u=$u, log=$log_file")

  sleep 2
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