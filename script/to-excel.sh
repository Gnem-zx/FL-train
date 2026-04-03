#!/usr/bin/env bash

set -euo pipefail

ENV_PATH="/home/dev/env"
PROJECT_DIR="/home/dev/deberta/train"

FULL_RESULTS_DIR="${FULL_RESULTS_DIR:-/home/dev/deberta/out/t5-base/full-model-diff}"
LORA_RESULTS_DIR="${LORA_RESULTS_DIR:-/home/dev/deberta/out/t5-base/full}"
OUTPUT_XLSX="${OUTPUT_XLSX:-/home/dev/deberta/out/t5-base/full-model-diff/full-model-diff.xlsx}"

FULL_SHEET_NAME="${FULL_SHEET_NAME:-full-model-diff}"
LORA_SHEET_NAME="${LORA_SHEET_NAME:-full}"

PYTHON_BIN="${PYTHON_BIN:-python}"

usage() {
  cat <<EOF
用法:
  bash to-excel.sh [output_xlsx]

示例:
  bash to-excel.sh
  bash to-excel.sh /home/dev/deberta/out/results_$(date +%Y%m%d_%H%M%S).xlsx
EOF
}

log() {
  echo "[$(date '+%F %T')] $*"
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ $# -ge 1 ]]; then
  OUTPUT_XLSX="$1"
fi

if [[ ! -d "$PROJECT_DIR" ]]; then
  echo "未找到项目目录: $PROJECT_DIR" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUTPUT_XLSX")"

# 激活环境
if [[ -f /opt/conda/etc/profile.d/conda.sh ]]; then
  source /opt/conda/etc/profile.d/conda.sh
  conda activate "$ENV_PATH"
elif [[ -f /opt/conda/bin/activate ]]; then
  source /opt/conda/bin/activate "$ENV_PATH"
else
  echo "未找到 conda 激活脚本" >&2
  exit 1
fi

cd "$PROJECT_DIR"

log "开始导出到: $OUTPUT_XLSX"

FOUND=0

# =========================
# full 结果
# =========================
if [[ -d "$FULL_RESULTS_DIR" ]]; then
  log "检测到 full 目录: $FULL_RESULTS_DIR"
  "$PYTHON_BIN" -m utils.export_full_results_to_excel \
    --full-dir "$FULL_RESULTS_DIR" \
    --output "$OUTPUT_XLSX" \
    --sheet-name "$FULL_SHEET_NAME"
  FOUND=1
else
  log "未找到 full 目录，跳过: $FULL_RESULTS_DIR"
fi

# =========================
# lora 结果
# =========================
if [[ -d "$LORA_RESULTS_DIR" ]]; then
  log "检测到 lora 目录: $LORA_RESULTS_DIR"
  "$PYTHON_BIN" -m utils.export_full_results_to_excel \
    --full-dir "$LORA_RESULTS_DIR" \
    --output "$OUTPUT_XLSX" \
    --sheet-name "$LORA_SHEET_NAME"
  FOUND=1
else
  log "未找到 lora 目录，跳过: $LORA_RESULTS_DIR"
fi

# =========================
# 如果两个都没找到
# =========================
if [[ "$FOUND" -eq 0 ]]; then
  log "没有找到任何结果目录 (full / lora)，脚本结束"
  exit 1
fi

log "导出完成: $OUTPUT_XLSX"