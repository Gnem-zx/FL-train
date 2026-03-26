#!/usr/bin/env bash

# 用法：
# bash /home/dev/deberta/script/full.sh --loss jsd
# bash /home/dev/deberta/script/full.sh --loss kl_mse
# bash /home/dev/deberta/script/full.sh --loss cross_entropy
#
# 说明：
# 1. 训练脚本位置：/home/dev/deberta/train/full/full_train.py
# 2. 启动方式：python -m full.full_train --lr xxx --u xxx --loss xxx
# 3. 要求 u 只能从 0~7 中取，且每个 u 只能使用一次
# 4. 因此最多只能并发 8 个任务

# ./full.sh  --loss jsd && ./full.sh  --loss kl_mse && ./full.sh  --loss cross_entropy

set -euo pipefail

# =========================
# 参数解析
# =========================
LOSS_FUNC=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --loss)
      LOSS_FUNC="$2"
      shift 2
      ;;
    *)
      echo "未知参数: $1" >&2
      echo "用法: bash full.sh --loss {jsd|kl_mse|cross_entropy}" >&2
      exit 1
      ;;
  esac
done

# 校验 --loss 是否提供
if [[ -z "$LOSS_FUNC" ]]; then
  echo "错误：必须指定 --loss 参数" >&2
  echo "用法: bash full.sh --loss {jsd|kl_mse|cross_entropy}" >&2
  exit 1
fi

# 校验 --loss 是否合法
VALID_LOSSES=("jsd" "kl_mse" "cross_entropy")
LOSS_VALID=false
for valid in "${VALID_LOSSES[@]}"; do
  if [[ "$LOSS_FUNC" == "$valid" ]]; then
    LOSS_VALID=true
    break
  fi
done

if [[ "$LOSS_VALID" == false ]]; then
  echo "错误：--loss 只能是 {jsd, kl_mse, cross_entropy}，当前值为: '$LOSS_FUNC'" >&2
  exit 1
fi

echo "使用损失函数: $LOSS_FUNC"

# =========================
# 基础配置
# =========================
PROJECT_DIR="/home/dev/deberta/train"
PYTHON_BIN="${PYTHON_BIN:-python}"
ENV_PATH="/home/dev/env"

# 指定学习率范围：1e-6 至于9e-5，21个
LEARNING_RATES=(
#    1e-6    # 极小值下限，微调敏感模型 (Howard & Ruder, 2018 ULMFiT)
#    2e-6
#    3e-6    # RLHF / instruction tuning 常用 (Ouyang et al., 2022 InstructGPT)
#    4e-6
#    5e-6    # 大模型 fine-tuning 保守值 (Touvron et al., 2023 LLaMA)
#    7e-6
    8e-6    # 过渡值，覆盖 5e-6 到 1e-5 区间
    1e-5    # BERT/GPT fine-tuning 下限 (Devlin et al., 2019)
#    2e-5    # BERT fine-tuning 推荐值 (Devlin et al., 2019)
#    3e-5    # Transformers fine-tuning 常用 (Devlin et al., 2019)
#    4e-5
#    5e-5    # GPT-3 fine-tuning 常用 (Brown et al., 2020)
#    7e-5
#    8e-5    # 过渡值，覆盖 5e-5 到 1e-4 区间
#    1e-4    # Adam 保守值，ViT fine-tuning (Dosovitskiy et al., 2021)
#    2e-4    # 过渡值，LoRA 训练常用 (Hu et al., 2022)
#    3e-4    # Adam 默认推荐值 (Kingma & Ba, 2015)
#    4e-4
#    5e-4    # CNN 训练常用 (Simonyan et al., 2015 VGG)
#    7e-4
#    8e-4    # 过渡值，覆盖 5e-4 到 1e-3 区间
#    1e-3    # SGD/Adam 通用推荐 (LeCun et al., 1998)
)

# 默认 GPU 候选编号： 一次训练4G，可以同时训练24次
#U_CANDIDATES=( 4 5 6 7  0 1 2 3
#               4 5 6 7  0 1 2 3
#               4 5 6 7  0 1 2 3 )

U_CANDIDATES=( 5 6 7 )

# 日志目录：按 loss 函数分组
LOG_DIR="/home/dev/deberta/logs/full/${LOSS_FUNC}"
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
echo "开始并发训练，loss=$LOSS_FUNC，共 ${#LEARNING_RATES[@]} 个任务..."

for index in "${!LEARNING_RATES[@]}"; do
  lr="${LEARNING_RATES[$index]}"
  u="${SELECTED_U[$index]}"
  log_file="$LOG_DIR/full_loss_${LOSS_FUNC}_lr_${lr}_u_${u}.log"

  echo "启动任务: lr=$lr, u=$u, loss=$LOSS_FUNC, log=$log_file"

  (
    set -euo pipefail
    cd /home/dev/deberta/train

    "$PYTHON_BIN" -m full.full_train \
      --lr   "$lr"        \
      --u    "$u"         \
      --loss "$LOSS_FUNC" \
      > "$log_file" 2>&1
  ) &

  PIDS+=("$!")
  JOB_LABELS+=("lr=$lr, u=$u, loss=$LOSS_FUNC, log=$log_file")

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

echo "全部任务完成。loss=$LOSS_FUNC，共 ${#LEARNING_RATES[@]} 个学习率实验已执行。"