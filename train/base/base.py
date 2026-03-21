"""基础模型分布预测基线测试脚本。

功能:
1) 使用 AutoModelForMultipleChoice 作为模型头。
2) 对每个选项单独前向，得到各选项分数，再通过 softmax 得到预测分布。
3) 与样本中的 options_dist 对比，计算 JSD 相似度(越大越好)与 EMD(越小越好)。
4) 输出详细样本结果和汇总结果到 JSON。
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, cast

import numpy as np
import torch
from scipy.spatial import distance
from scipy.stats import wasserstein_distance
from tqdm import tqdm
from transformers import AutoModelForMultipleChoice, DebertaV2Tokenizer

from utils.myutils import (set_seed, normalize_distribution,
                           compute_emd_score , compute_jsd_score)

DEFAULT_MODEL_PATH = "/models/deberta-v3-base"
DEFAULT_TEST_DATA_PATH = "/home/dev/deberta/data/checked/fast-test.json"
DEFAULT_OUTPUT_DIR = "/home/dev/deberta/out/base"


def parse_args() -> argparse.Namespace:
	"""
	参数解析
	"""
	parser = argparse.ArgumentParser(description="基础模型分布预测基线评估")
	parser.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH, help="模型目录")
	parser.add_argument("--test-data-path", type=str, default=DEFAULT_TEST_DATA_PATH, help="测试数据 JSON")
	parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="输出目录")
	parser.add_argument("--output-prefix", type=str, default="base_eval", help="输出文件名前缀")
	parser.add_argument("--max-length", type=int, default=320, help="tokenizer 最大长度")
	parser.add_argument("--max-samples", type=int, default=0, help="仅评估前 N 条，0 表示全量")
	parser.add_argument("--device", type=str, default="auto", help="auto/cpu/cuda[:idx]")
	parser.add_argument("--disable-coarse", action="store_true", help="仅评估细粒度，不计算粗粒度")
	return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
	"""
	加载GPU或者cpu
	"""
	if device_arg == "auto":
		return torch.device("cuda" if torch.cuda.is_available() else "cpu")
	if device_arg.startswith("cuda") and not torch.cuda.is_available():
		raise ValueError("指定了 CUDA 设备，但当前环境不可用 CUDA")
	return torch.device(device_arg)


def load_json_list(path: str) -> List[Dict]:
	with open(path, "r", encoding="utf-8") as f:
		data = json.load(f)
	if not isinstance(data, list):
		raise ValueError(f"数据文件必须是 list，当前类型: {type(data)}")
	return data


def save_json(path: str, content: Dict) -> None:
	with open(path, "w", encoding="utf-8") as f:
		json.dump(content, f, indent=2, ensure_ascii=False)


def stable_softmax(logits: List[float]) -> np.ndarray:
	"""
	结果归一化
	"""
	x = np.asarray(logits, dtype=np.float64)
	if x.size == 0:
		return x
	x = np.nan_to_num(x, nan=-1e9, posinf=1e9, neginf=-1e9)
	x = x - np.max(x)
	exps = np.exp(x)
	return normalize_distribution(exps)


def parse_option_key(option_text: str, fallback_index: int) -> str:
	# 常见格式: "(A)xxx" / "A.xxx"，提取首个选项字母
	m = re.match(r"\s*[([]?([A-Za-z])[)\].:]?", option_text)
	if m:
		return m.group(1).upper()
	return chr(ord("A") + fallback_index)


def build_question_text(item: Dict) -> str:
	instruction = str(item.get("instruction", "") or "")
	user_input = str(item.get("input", "") or "")
	return (instruction + user_input).strip()


def to_english_class(name: str) -> str:
	mapping = {
		"第一类": "Class 1",
		"第二类": "Class 2",
		"第三类": "Class 3",
		"第四类": "Class 4",
		"第五类": "Class 5",
	}
	return mapping.get(name, name)


def extract_option_key(option_text: str) -> Optional[str]:
	match = re.match(r"^\(?([A-Za-z])\)", option_text.strip())
	if match:
		return match.group(1).upper()
	return None


def extract_gold_distribution(item: Dict, option_keys: List[str]) -> np.ndarray:
	options_dist = item.get("options_dist")
	if not isinstance(options_dist, dict):
		raise ValueError("缺少 options_dist 或格式错误")
	values = [float(options_dist.get(key, 0.0)) for key in option_keys]
	return normalize_distribution(np.asarray(values, dtype=np.float64))


def score_options_batch(
	model: Any,
	tokenizer: Any,
	question_text: str,
	option_texts: List[str],
	max_length: int,
	device: torch.device,
	) -> List[float]:
	if not option_texts:
		return []

	encoded = tokenizer(
		[question_text] * len(option_texts),
		option_texts,
		padding=True,
		truncation=True,
		max_length=max_length,
		return_tensors="pt",
	)

	# AutoModelForMultipleChoice 期望维度: [batch, num_choices, seq_len]
	input_ids = encoded["input_ids"].unsqueeze(0).to(device)
	attention_mask = encoded["attention_mask"].unsqueeze(0).to(device)
	token_type_ids = encoded.get("token_type_ids")
	if token_type_ids is not None:
		token_type_ids = token_type_ids.unsqueeze(0).to(device)

	with torch.no_grad():
		outputs = model(
			input_ids=input_ids,
			attention_mask=attention_mask,
			token_type_ids=token_type_ids,
		)
	return outputs.logits.squeeze(0).detach().cpu().tolist()


def build_coarse_choice_texts(item: Dict) -> Tuple[List[str], List[str]]:
	new_point = item.get("new_point")
	options = item.get("options")
	if not isinstance(new_point, dict) or not isinstance(options, list):
		raise ValueError("粗粒度样本缺少 new_point 或 options")

	option_lookup: Dict[str, str] = {}
	for option_text in options:
		key = extract_option_key(str(option_text))
		if key is not None:
			option_lookup[key] = str(option_text).strip()

	class_names = list(new_point.keys())
	choice_texts: List[str] = []
	for class_name in class_names:
		option_keys = new_point.get(class_name, [])
		resolved = [option_lookup.get(str(k).upper(), str(k)) for k in option_keys]
		choice_texts.append(f"{to_english_class(str(class_name))}: {' '.join(resolved)}".strip())

	return class_names, choice_texts


def extract_coarse_gold_distribution(item: Dict, class_names: List[str]) -> np.ndarray:
	new_options_dist = item.get("new_options_dist")
	if not isinstance(new_options_dist, dict):
		raise ValueError("粗粒度样本缺少 new_options_dist")
	values = [float(new_options_dist.get(name, 0.0)) for name in class_names]
	return normalize_distribution(np.asarray(values, dtype=np.float64))


def build_summary(
	details: List[Dict],
	errors: List[Dict[str, str]],
	num_total: int,
	grouped_jsd: Dict[int, List[float]],
	grouped_emd: Dict[int, List[float]],
	grouped_nemd: Dict[int, List[float]],
) -> Dict[str, Any]:
	all_jsd = [x["jsd"] for x in details]
	all_emd = [x["emd"] for x in details]
	all_nemd = [x["normalized_emd"] for x in details]

	by_num_options: Dict[str, Dict[str, float | int]] = {}

	summary: Dict[str, Any] = {
		"num_total": num_total,
		"num_success": len(details),
		"num_skipped": len(errors),
		"jsd": {
			"mean": float(np.mean(all_jsd)) if all_jsd else 0.0,
			"std": float(np.std(all_jsd)) if all_jsd else 0.0,
			"min": float(np.min(all_jsd)) if all_jsd else 0.0,
			"max": float(np.max(all_jsd)) if all_jsd else 0.0,
		},
		"emd": {
			"mean": float(np.mean(all_emd)) if all_emd else 0.0,
			"std": float(np.std(all_emd)) if all_emd else 0.0,
			"min": float(np.min(all_emd)) if all_emd else 0.0,
			"max": float(np.max(all_emd)) if all_emd else 0.0,
		},
		"normalized_emd": {
			"mean": float(np.mean(all_nemd)) if all_nemd else 0.0,
			"std": float(np.std(all_nemd)) if all_nemd else 0.0,
			"min": float(np.min(all_nemd)) if all_nemd else 0.0,
			"max": float(np.max(all_nemd)) if all_nemd else 0.0,
		},
		"by_num_options": by_num_options,
		"errors_preview": errors[:20],
	}

	for k in sorted(grouped_jsd.keys()):
		by_num_options[f"{k}opts"] = {
			"count": len(grouped_jsd[k]),
			"jsd_mean": float(np.mean(grouped_jsd[k])),
			"emd_mean": float(np.mean(grouped_emd[k])),
			"normalized_emd_mean": float(np.mean(grouped_nemd[k])),
		}

	return summary


def evaluate_fine(
	model: Any,
	tokenizer: Any,
	data: List[Dict],
	max_length: int,
	device: torch.device,
) -> Tuple[List[Dict], Dict]:
	details: List[Dict] = []
	errors: List[Dict[str, str]] = []

	grouped_jsd: Dict[int, List[float]] = defaultdict(list)
	grouped_emd: Dict[int, List[float]] = defaultdict(list)
	grouped_nemd: Dict[int, List[float]] = defaultdict(list)

	for item in tqdm(data, desc="Evaluating fine"):
		sample_id = str(item.get("id", ""))
		options = item.get("options")
		if not isinstance(options, list) or len(options) == 0:
			errors.append({"id": sample_id, "reason": "options 缺失或为空"})
			continue

		try:
			option_keys = [parse_option_key(opt, i) for i, opt in enumerate(options)]
			gold_probs = extract_gold_distribution(item, option_keys)
			question_text = build_question_text(item)

			logits = score_options_batch(model, tokenizer, question_text, [str(option) for option in options], max_length, device)
			pred_probs = stable_softmax(logits)

			jsd = compute_jsd_score(pred_probs, gold_probs)
			emd = compute_emd_score(pred_probs, gold_probs)
			num_options = len(options)
			nemd = emd / max(num_options - 1, 1)

			grouped_jsd[num_options].append(jsd)
			grouped_emd[num_options].append(emd)
			grouped_nemd[num_options].append(nemd)

			details.append(
				{
					"id": sample_id,
					"num_options": num_options,
					"option_keys": option_keys,
					"options": options,
					"raw_logits": logits,
					"pred_probs": pred_probs.tolist(),
					"gold_probs": gold_probs.tolist(),
					"jsd": jsd,
					"emd": emd,
					"normalized_emd": nemd,
				}
			)
		except Exception as e:  # noqa: BLE001
			errors.append({"id": sample_id, "reason": str(e)})

	summary = build_summary(
		details=details,
		errors=errors,
		num_total=len(data),
		grouped_jsd=grouped_jsd,
		grouped_emd=grouped_emd,
		grouped_nemd=grouped_nemd,
	)
	return details, summary


def evaluate_coarse(
	model: Any,
	tokenizer: Any,
	data: List[Dict],
	max_length: int,
	device: torch.device,
) -> Tuple[List[Dict], Dict[str, Any]]:
	details: List[Dict] = []
	errors: List[Dict[str, str]] = []

	grouped_jsd: Dict[int, List[float]] = defaultdict(list)
	grouped_emd: Dict[int, List[float]] = defaultdict(list)
	grouped_nemd: Dict[int, List[float]] = defaultdict(list)

	for item in tqdm(data, desc="Evaluating coarse"):
		sample_id = str(item.get("id", ""))
		try:
			question_text = build_question_text(item)
			class_names, choice_texts = build_coarse_choice_texts(item)
			if len(choice_texts) == 0:
				raise ValueError("粗粒度类别为空")

			gold_probs = extract_coarse_gold_distribution(item, class_names)
			logits = score_options_batch(model, tokenizer, question_text, choice_texts, max_length, device)
			pred_probs = stable_softmax(logits)

			jsd = compute_jsd_score(pred_probs, gold_probs)
			emd = compute_emd_score(pred_probs, gold_probs)
			num_classes = len(choice_texts)
			nemd = emd / max(num_classes - 1, 1)

			grouped_jsd[num_classes].append(jsd)
			grouped_emd[num_classes].append(emd)
			grouped_nemd[num_classes].append(nemd)

			details.append(
				{
					"id": sample_id,
					"num_classes": num_classes,
					"class_names": class_names,
					"choice_texts": choice_texts,
					"raw_logits": logits,
					"pred_probs": pred_probs.tolist(),
					"gold_probs": gold_probs.tolist(),
					"jsd": jsd,
					"emd": emd,
					"normalized_emd": nemd,
				}
			)
		except Exception as e:  # noqa: BLE001
			errors.append({"id": sample_id, "reason": str(e)})

	summary = build_summary(
		details=details,
		errors=errors,
		num_total=len(data),
		grouped_jsd=grouped_jsd,
		grouped_emd=grouped_emd,
		grouped_nemd=grouped_nemd,
	)
	return details, summary


def main() -> None:
	args = parse_args()
	device = resolve_device(args.device)

	os.makedirs(args.output_dir, exist_ok=True)
	timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
	detail_path = os.path.join(args.output_dir, f"{args.output_prefix}_{timestamp}_details.json")
	summary_path = os.path.join(args.output_dir, f"{args.output_prefix}_{timestamp}_summary.json")

	print(f"[Info] Loading tokenizer/model from: {args.model_path}")
	tokenizer = DebertaV2Tokenizer.from_pretrained(args.model_path, use_fast=False, fix_mistral_regex=True)
	model = AutoModelForMultipleChoice.from_pretrained(args.model_path)
	model.to(device)
	model.eval()

	set_seed(42)

	print(f"[Info] Loading test data: {args.test_data_path}")
	data = load_json_list(args.test_data_path)
	if args.max_samples > 0:
		data = data[: args.max_samples]
	print(f"[Info] Samples to evaluate: {len(data)}")
	print(f"[Info] Device: {device}")

	fine_details, fine_summary = evaluate_fine(model, tokenizer, data, args.max_length, device)
	coarse_details: List[Dict] = []
	coarse_summary: Dict[str, Any] = {
		"disabled": bool(args.disable_coarse),
	}
	if not args.disable_coarse:
		coarse_details, coarse_summary = evaluate_coarse(model, tokenizer, data, args.max_length, device)

	metadata = {
		"model_path": args.model_path,
		"test_data_path": args.test_data_path,
		"max_length": args.max_length,
		"max_samples": args.max_samples,
		"device": str(device),
		"created_at": timestamp,
	}

	save_json(
		detail_path,
		{
			"meta": metadata,
			"fine_results": fine_details,
			"coarse_results": coarse_details,
		},
	)
	save_json(
		summary_path,
		{
			"meta": metadata,
			"fine_summary": fine_summary,
			"coarse_summary": coarse_summary,
		},
	)

	print("[Done] 评估完成")
	print(f"[Done] Detail: {detail_path}")
	print(f"[Done] Summary: {summary_path}")
	print(f"[Done] Fine JSD mean: {fine_summary['jsd']['mean']:.6f}")
	print(f"[Done] Fine EMD mean: {fine_summary['emd']['mean']:.6f}")
	print(f"[Done] Fine nEMD mean: {fine_summary['normalized_emd']['mean']:.6f}")
	if not args.disable_coarse:
		print(f"[Done] Coarse JSD mean: {coarse_summary['jsd']['mean']:.6f}")
		print(f"[Done] Coarse EMD mean: {coarse_summary['emd']['mean']:.6f}")
		print(f"[Done] Coarse nEMD mean: {coarse_summary['normalized_emd']['mean']:.6f}")


if __name__ == "__main__":
	main()
