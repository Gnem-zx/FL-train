#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
汇总 full 目录下所有训练实验的 results.json，并导出为一个 Excel 文件。

默认行为：
- 自动扫描：<repo>/full/**/results.json
- 输出文件：<repo>/full/full_results_summary.xlsx

用法示例：
    python -m utils.export_full_results_to_excel --full-dir /home/dev/deberta/out/full --output /home/dev/deberta/out/results313.xlsx --sheet-name full_results &&  \
        python -m utils.export_full_results_to_excel --full-dir /home/dev/deberta/out/lora --output /home/dev/deberta/out/results313.xlsx --sheet-name lora_results
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

try:
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Font
except ImportError:
    print("缺少依赖 openpyxl，请先安装：pip install openpyxl", file=sys.stderr)
    sys.exit(1)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    default_full_dir = repo_root / "full"
    default_output = default_full_dir / "full_results_summary.xlsx"

    parser = argparse.ArgumentParser(description="将 full 目录下所有 results.json 汇总到一个 Excel")
    parser.add_argument(
        "--full-dir",
        type=str,
        default=str(default_full_dir),
        help="full 目录路径（默认：项目根目录下 full）",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="**/results.json",
        help="搜索 results.json 的 glob 模式（默认：**/results.json）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(default_output),
        help="输出 Excel 文件路径（默认：full/full_results_summary.xlsx）",
    )
    parser.add_argument(
        "--sheet-name",
        type=str,
        default=None,
        help="写入的工作表名称；默认根据目录名自动生成（如 full_results / lora_results）",
    )
    return parser.parse_args()


def sanitize_sheet_name(name: str) -> str:
    invalid_chars = set(r'[]:*?/\\')
    sanitized = "".join("_" if ch in invalid_chars else ch for ch in name).strip()
    if not sanitized:
        sanitized = "results"
    return sanitized[:31]


def derive_sheet_name(results_dir: Path, custom_sheet_name: str | None) -> str:
    if custom_sheet_name:
        return sanitize_sheet_name(custom_sheet_name)
    return sanitize_sheet_name(f"{results_dir.name}_results")


def infer_loss_type(model_group: str) -> str:
    group = model_group.lower()
    if "cross_entropy" in group:
        return "cross_entropy"
    if "kl_mse" in group:
        return "kl_mse"
    if "jsd" in group:
        return "jsd"
    return ""


def normalize_cell(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return value


def collect_rows(full_dir: Path, pattern: str) -> List[Dict[str, Any]]:
    result_paths = sorted(p for p in full_dir.glob(pattern) if p.is_file())
    rows: List[Dict[str, Any]] = []

    for result_path in result_paths:
        try:
            with result_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            print(f"[WARN] 跳过无法读取的文件: {result_path} ({exc})", file=sys.stderr)
            continue

        run_dir = result_path.parent
        model_group = run_dir.parent.name if run_dir.parent else ""
        run_name = run_dir.name

        config = data.get("config", {}) or {}
        test_metrics = data.get("test_metrics", {}) or {}

        is_lora = "base_model_path" in config or any(k.startswith("lora_") for k in config)

        row: Dict[str, Any] = {
            "task_type": "lora" if is_lora else "full",
            "model_group": model_group,
            "run_name": run_name,
            "result_json_path": str(result_path.resolve()),
            "best_epoch": data.get("best_epoch"),
            "best_valid_jsd": data.get("best_valid_jsd"),
        }

        for k, v in test_metrics.items():
            row[f"test_{k}"] = v

        for k, v in config.items():
            row[f"config_{k}"] = normalize_cell(v)

        row["config_model_path"] = config.get("model_name") or config.get("base_model_path") or ""

        if not row.get("config_loss_type"):
            row["config_loss_type"] = infer_loss_type(model_group)

        rows.append(row)

    return rows


def _sorted_jsd_bucket_keys(all_keys: set[str]) -> List[str]:
    pairs = []
    for key in all_keys:
        matched = re.match(r"^test_jsd_(\d+)(class|opts)$", key)
        if not matched:
            continue
        bucket_num = int(matched.group(1))
        bucket_type = matched.group(2)
        # class 放前，opts 放后；同类型按数字升序
        bucket_type_order = 0 if bucket_type == "class" else 1
        pairs.append((bucket_type_order, bucket_num, key))

    pairs.sort(key=lambda x: (x[0], x[1]))
    return [key for _, _, key in pairs]


def ordered_headers(rows: List[Dict[str, Any]]) -> List[str]:
    preferred = [
        "task_type",
        "config_loss_type",
        "test_jsd",
        "config_learning_rate", # 学习率
        "test_emd",
        "test_jsd_std",
        "test_emd_std",
        "best_epoch",
        "best_valid_jsd",
        "config_max_length", # 输入最长度
        "config_batch_size", # 训练批次大小
        "config_num_epochs", # 训练轮数
        "config_warmup_ratio", # 学习率预热比例
        "config_weight_decay", # 权重衰减
        "config_gradient_accumulation_steps", # 梯度累积步数
        "config_max_grad_norm", # 最大梯度范数
        "config_num_classes", # 类别数
        "config_max_num_options", # 最大选项数
        "config_seed", # 随机种子
        "config_base_model_path", # 基础模型路径
        "config_model_path", # 
        "config_temperature",
        "config_kl_weight",
        "config_mse_weight",
        "config_lora_r",
        "config_lora_alpha",
        "config_lora_dropout",
        "config_lora_target_modules",
        "model_group",
        "run_name",
        "result_json_path",
        "config_model_name",
        "config_train_data_path",
        "config_valid_data_path",
        "config_test_data_path",
        "config_output_dir",
        "config_dataloader_num_workers",
    ]

    all_keys = set()
    for row in rows:
        all_keys.update(row.keys())

    # 仅保留实际出现过的字段，避免出现整列为空的表头
    headers = [key for key in preferred if key in all_keys]

    # 动态补齐按桶指标（如 test_jsd_2class / test_jsd_4opts）
    bucket_keys = _sorted_jsd_bucket_keys(all_keys)
    headers.extend([key for key in bucket_keys if key in all_keys and key not in headers])

    remaining = sorted(key for key in all_keys if key not in headers)
    headers.extend(remaining)
    return headers


def autosize_columns(ws) -> None:
    for col_cells in ws.columns:
        col_letter = col_cells[0].column_letter
        max_len = 0
        for cell in col_cells:
            value = "" if cell.value is None else str(cell.value)
            if len(value) > max_len:
                max_len = len(value)
        ws.column_dimensions[col_letter].width = min(max(max_len + 2, 12), 80)


def write_excel(rows: List[Dict[str, Any]], output_path: Path, sheet_name: str) -> None:
    if output_path.exists():
        wb = load_workbook(output_path)
    else:
        wb = Workbook()
        default_ws = wb.active
        if default_ws is not None:
            wb.remove(default_ws)

    if sheet_name in wb.sheetnames:
        del wb[sheet_name]

    ws = wb.create_sheet(title=sheet_name)

    if not rows:
        ws.append(["message"])
        ws.append(["未找到 results.json"])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        wb.save(output_path)
        return

    headers = ordered_headers(rows)
    ws.append(headers)

    for cell in ws[1]:
        cell.font = Font(bold=True)

    for row in rows:
        ws.append([normalize_cell(row.get(h, "")) for h in headers])

    ws.freeze_panes = "A2"
    autosize_columns(ws)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_path)


def main() -> None:
    args = parse_args()
    full_dir = Path(args.full_dir).resolve()
    output_path = Path(args.output).resolve()
    sheet_name = derive_sheet_name(full_dir, args.sheet_name)

    if not full_dir.exists() or not full_dir.is_dir():
        print(f"[ERROR] full 目录不存在: {full_dir}", file=sys.stderr)
        sys.exit(2)

    rows = collect_rows(full_dir, args.pattern)
    write_excel(rows, output_path, sheet_name)

    print(f"扫描目录: {full_dir}")
    print(f"匹配文件数: {len(rows)}")
    print(f"写入Sheet: {sheet_name}")
    print(f"输出文件: {output_path}")


if __name__ == "__main__":
    main()
