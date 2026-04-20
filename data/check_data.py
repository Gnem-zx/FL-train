# -*- coding: utf-8 -*-
"""
数据一致性检查脚本

检查项：
1. 细粒度/粗粒度构建输入后的最小/最大 token 长度，附示例文本
2. 基于构建后的输入文本查重（细粒度、粗粒度各自独立）
3. 每个数据集的样本数量

输出：data_check_report.json，按 train/valid/test 分类保存
额外输出：去重后数据文件（默认 new-train.json、new-valid.json、new-test.json）

用法示例：
python check_data.py \
  --model-name "/home/gjg/mzx/microsoft/deberta-v3-base" \
  --train "/home/gjg/code-service-mzx/lora-deberta/data/wvs_train_p.json" \
  --valid "/home/gjg/code-service-mzx/lora-deberta/data/wvs_valid_p.json" \
  --test  "/home/gjg/code-service-mzx/lora-deberta/data/wvs_test_p.json"
"""

import argparse
import json
import os
from typing import Any, Dict, List

from transformers import AutoTokenizer


def read_json(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, data: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# 与 fine-grained 训练一致的输入构造

def build_fine_input(item: Dict[str, Any]) -> str:
    text = item.get("instruction", "") + item.get("input", "")
    for opt in item.get("options", []):
        text += opt + " "
    return text.strip()


# 与 coarse-grained 训练一致的输入构造

def build_coarse_input(item: Dict[str, Any]) -> str:
    def to_english_class(name: str) -> str:
        mapping = {
            "第一类": "Class 1",
            "第二类": "Class 2",
            "第三类": "Class 3",
            "第四类": "Class 4",
            "第五类": "Class 5",
        }
        return mapping.get(name, name)

    text = item.get("instruction", "") + item.get("input", "")
    for opt in item.get("options", []):
        text += opt + " "

    text += "\nCoarse categories: "
    new_point = item.get("new_point", {})
    for class_name, options in new_point.items():
        class_name_en = to_english_class(class_name)
        text += f"{class_name_en} includes {','.join(options)}; "

    return text.strip()


def token_length(text: str, tokenizer: AutoTokenizer) -> int:
    enc = tokenizer(
        text,
        truncation=False,
        add_special_tokens=True,
        return_attention_mask=False,
        return_token_type_ids=False,
    )
    return len(enc["input_ids"])


def deduplicate_by_fine_input(path: str) -> Dict[str, Any]:
    data = read_json(path)
    seen = set()
    deduped: List[Dict[str, Any]] = []

    for item in data:
        key = build_fine_input(item)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)

    return {
        "original_count": len(data),
        "deduplicated_count": len(deduped),
        "removed_count": len(data) - len(deduped),
        "data": deduped,
    }


def collect_stats(split_name: str, path: str, tokenizer: AutoTokenizer) -> Dict[str, Any]:
    data = read_json(path)

    fine_lengths: List[int] = []
    coarse_lengths: List[int] = []
    fine_text_to_ids: Dict[str, List[str]] = {}
    coarse_text_to_ids: Dict[str, List[str]] = {}

    min_fine = None  # (len, id, text)
    max_fine = None
    min_coarse = None
    max_coarse = None

    for item in data:
        sid = str(item.get("id", ""))

        fine_text = build_fine_input(item)
        coarse_text = build_coarse_input(item)

        fine_len = token_length(fine_text, tokenizer)
        coarse_len = token_length(coarse_text, tokenizer)

        fine_lengths.append(fine_len)
        coarse_lengths.append(coarse_len)

        fine_text_to_ids.setdefault(fine_text, []).append(sid)
        coarse_text_to_ids.setdefault(coarse_text, []).append(sid)

        if (min_fine is None) or (fine_len < min_fine[0]):
            min_fine = (fine_len, sid, fine_text)
        if (max_fine is None) or (fine_len > max_fine[0]):
            max_fine = (fine_len, sid, fine_text)

        if (min_coarse is None) or (coarse_len < min_coarse[0]):
            min_coarse = (coarse_len, sid, coarse_text)
        if (max_coarse is None) or (coarse_len > max_coarse[0]):
            max_coarse = (coarse_len, sid, coarse_text)

    def build_dups(mapping: Dict[str, List[str]]):
        return [
            {"count": len(v), "ids": v, "input": k}
            for k, v in mapping.items()
            if len(v) > 1
        ]

    fine_dups = build_dups(fine_text_to_ids)
    coarse_dups = build_dups(coarse_text_to_ids)

    return {
        "num_samples": len(data),
        "fine": {
            "min_length": min_fine[0] if min_fine else None,
            "min_example": {"id": min_fine[1], "input": min_fine[2]} if min_fine else None,
            "max_length": max_fine[0] if max_fine else None,
            "max_example": {"id": max_fine[1], "input": max_fine[2]} if max_fine else None,
            "num_duplicates": len(fine_dups),
            "duplicates": fine_dups,
        },
        "coarse": {
            "min_length": min_coarse[0] if min_coarse else None,
            "min_example": {"id": min_coarse[1], "input": min_coarse[2]} if min_coarse else None,
            "max_length": max_coarse[0] if max_coarse else None,
            "max_example": {"id": max_coarse[1], "input": max_coarse[2]} if max_coarse else None,
            "num_duplicates": len(coarse_dups),
            "duplicates": coarse_dups,
        },
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="/home/gjg/mzx/model/deberta-v3-base")
    parser.add_argument("--train", default="/home/gjg/mzx/lora-deberta/data/wvs_train_p.json")
    parser.add_argument("--valid", default="/home/gjg/mzx/lora-deberta/data/wvs_valid_p.json")
    parser.add_argument("--test", default="/home/gjg/mzx/lora-deberta/data/wvs_test_p.json")
    parser.add_argument("--output", default="data_check_report.json")
    parser.add_argument("--new-train", default="new-train.json")
    parser.add_argument("--new-valid", default="new-valid.json")
    parser.add_argument("--new-test", default="new-test.json")
    return parser.parse_args()


def main():
    args = parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True, fix_mistral_regex=True)

    report = {
        "train": collect_stats("train", args.train, tokenizer),
        "valid": collect_stats("valid", args.valid, tokenizer),
        "test": collect_stats("test", args.test, tokenizer),
    }

    train_dedup = deduplicate_by_fine_input(args.train)
    valid_dedup = deduplicate_by_fine_input(args.valid)
    test_dedup = deduplicate_by_fine_input(args.test)

    write_json(args.new_train, train_dedup["data"])
    write_json(args.new_valid, valid_dedup["data"])
    write_json(args.new_test, test_dedup["data"])

    report["dedup"] = {
        "mode": "fine_input",
        "train": {
            "original_count": train_dedup["original_count"],
            "deduplicated_count": train_dedup["deduplicated_count"],
            "removed_count": train_dedup["removed_count"],
            "output": os.path.abspath(args.new_train),
        },
        "valid": {
            "original_count": valid_dedup["original_count"],
            "deduplicated_count": valid_dedup["deduplicated_count"],
            "removed_count": valid_dedup["removed_count"],
            "output": os.path.abspath(args.new_valid),
        },
        "test": {
            "original_count": test_dedup["original_count"],
            "deduplicated_count": test_dedup["deduplicated_count"],
            "removed_count": test_dedup["removed_count"],
            "output": os.path.abspath(args.new_test),
        },
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Report saved to {os.path.abspath(args.output)}")
    print(f"Dedup train saved to {os.path.abspath(args.new_train)}")
    print(f"Dedup valid saved to {os.path.abspath(args.new_valid)}")
    print(f"Dedup test saved to {os.path.abspath(args.new_test)}")


if __name__ == "__main__":
    main()
