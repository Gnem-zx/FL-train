#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LoRA fine-grained inference script.

Given a LoRA training output directory, this script loads the saved config,
reuses the LoRA test-set pipeline, runs inference on the test set, and writes
per-sample predictions with JSD/EMD scores.

Example:
  python -m reason.reason --lora_dir /home/dev/model-train/out-lora/deberta-v3-large/lora/lora_train_20260429_122007
"""

import argparse
import json
import logging
import os
import re
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from peft import PeftModel
from tqdm import tqdm

from lora.dataset import FineGrainedCollator, FineGrainedDataset
from lora.lora_tools import load_encoder_from_full_checkpoint
from lora.model import FineGrainedDistributionModel, load_prediction_head_state
from utils.myutils import (
	compute_emd_score,
	compute_jsd_score,
	filter_missing_fields,
	load_config,
	load_data,
	normalize_distribution,
)


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="LoRA fine-grained inference")
	parser.add_argument(
		"--lora_dir",
		type=str,
		required=True,
		help="LoRA training output directory (contains config.json and best_model)",
	)
	parser.add_argument(
		"--output",
		type=str,
		default=None,
		help="Output JSON path (default: <lora_dir>/test_predictions.json)",
	)
	parser.add_argument("--u", type=int, default=0, help="GPU index, default 0")
	parser.add_argument(
		"--batch_size",
		type=int,
		default=None,
		help="Override batch_size in config",
	)
	parser.add_argument(
		"--max_length",
		type=int,
		default=None,
		help="Override max_length in config",
	)
	return parser.parse_args()


def setup_logger() -> logging.Logger:
	logging.basicConfig(
		level=logging.INFO,
		format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
		datefmt="%Y-%m-%d %H:%M:%S",
	)
	return logging.getLogger("lora_reason")


def resolve_device(gpu_index: int) -> torch.device:
	if not torch.cuda.is_available():
		return torch.device("cpu")

	if gpu_index < 0 or gpu_index >= torch.cuda.device_count():
		raise ValueError(
			f"GPU index {gpu_index} out of range; available={torch.cuda.device_count()}"
		)

	device = torch.device(f"cuda:{gpu_index}")
	torch.cuda.set_device(device)
	return device


def parse_option_keys(options: List[str]) -> List[str]:
	keys = []
	for idx, opt in enumerate(options):
		match = re.match(r"^\(\s*([A-Za-z])\s*\)", opt.strip())
		if match:
			keys.append(match.group(1).upper())
		else:
			keys.append(chr(ord("A") + idx))
	return keys


def load_lora_config(lora_dir: str, logger: logging.Logger) -> Dict:
	config_path = os.path.join(lora_dir, "config.json")
	if not os.path.exists(config_path):
		raise FileNotFoundError(f"config.json not found: {config_path}")

	config = load_config(config_path)
	best_model_dir = os.path.join(lora_dir, "best_model")
	if not os.path.isdir(best_model_dir):
		raise FileNotFoundError(f"best_model directory not found: {best_model_dir}")

	model_config_path = os.path.join(best_model_dir, "model_config.json")
	if os.path.exists(model_config_path):
		with open(model_config_path, "r", encoding="utf-8") as f:
			model_config = json.load(f)
		config.setdefault("base_model_path", model_config.get("base_model_path"))
		config.setdefault("max_num_options", model_config.get("max_num_options"))
		config.setdefault(
			"classifier_hidden_dim", model_config.get("classifier_hidden_dim", 256)
		)
		temp_bounds = model_config.get("temperature_bounds", {})
		config.setdefault("temperature_min", temp_bounds.get("min", 0.2))
		config.setdefault("temperature_max", temp_bounds.get("max", 5.0))
	else:
		logger.warning("model_config.json not found in best_model; using config.json")

	config["_best_model_dir"] = best_model_dir
	return config


def main() -> None:
	args = parse_args()
	logger = setup_logger()

	config = load_lora_config(args.lora_dir, logger)
	best_model_dir = config["_best_model_dir"]

	if args.batch_size is not None:
		config["batch_size"] = args.batch_size
	if args.max_length is not None:
		config["max_length"] = args.max_length

	test_data_path = config.get("test_data_path")
	base_model_path = config.get("base_model_path")
	if not test_data_path:
		raise ValueError("test_data_path missing in config.json")
	if not base_model_path:
		raise ValueError("base_model_path missing in config.json")

	output_path = args.output or os.path.join(args.lora_dir, "test_predictions.json")

	logger.info("Loading test data: %s", test_data_path)
	test_data = load_data(test_data_path)
	test_data = filter_missing_fields(
		test_data, ["options", "options_dist"], "test", logger
	)
	logger.info("Test samples: %d", len(test_data))

	device = resolve_device(args.u)
	logger.info("Device: %s", device)

	tokenizer = AutoTokenizer.from_pretrained(base_model_path, use_fast=False)
	model = FineGrainedDistributionModel(
		model_name_or_path=base_model_path,
		max_num_options=int(config.get("max_num_options", 10)),
		load_pretrained=False,
		temperature=float(config.get("temperature", 1.0)),
		classifier_hidden_dim=int(config.get("classifier_hidden_dim", 256)),
		temperature_min=float(config.get("temperature_min", 0.2)),
		temperature_max=float(config.get("temperature_max", 5.0)),
	)
	logger.info("Backbone type: %s", model.backbone_type)

	load_encoder_from_full_checkpoint(model, base_model_path, logger)
	model.encoder = PeftModel.from_pretrained(
		model.encoder, os.path.join(best_model_dir, "lora_weights")
	)

	head_state = torch.load(
		os.path.join(best_model_dir, "classifier.bin"), map_location="cpu"
	)
	load_prediction_head_state(model, head_state)

	model.to(device)
	model.eval()

	mixed_precision = str(config.get("mixed_precision", "none")).lower()
	use_fp16 = mixed_precision == "fp16" and device.type == "cuda"
	use_bf16 = mixed_precision == "bf16" and device.type == "cuda"
	amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

	collator = FineGrainedCollator(tokenizer, int(config.get("max_length", 300)))
	test_dataset = FineGrainedDataset(
		test_data,
		tokenizer,
		int(config.get("max_length", 300)),
		int(config.get("max_num_options", 10)),
	)
	test_loader = DataLoader(
		test_dataset,
		batch_size=int(config.get("batch_size", 8)),
		shuffle=False,
		num_workers=int(config.get("dataloader_num_workers", 0)),
		collate_fn=collator,
		pin_memory=True,
	)

	results: List[Dict] = []
	jsd_scores: List[float] = []
	emd_scores: List[float] = []

	with torch.no_grad():
		for batch in tqdm(test_loader, desc="Predicting", leave=False):
			input_ids = batch["input_ids"].to(device)
			attention_mask = batch["attention_mask"].to(device)
			token_type_ids = batch.get("token_type_ids")
			if token_type_ids is not None:
				token_type_ids = token_type_ids.to(device)

			num_options = batch["num_options"]
			raw_items = batch["raw_items"]
			labels = batch["labels"].cpu().numpy()

			if device.type == "cuda":
				with torch.autocast(
					device_type="cuda",
					dtype=amp_dtype,
					enabled=(use_fp16 or use_bf16),
				):
					pred_probs = model(
						input_ids, attention_mask, token_type_ids, num_options
					)
			else:
				pred_probs = model(input_ids, attention_mask, token_type_ids, num_options)

			pred_probs_np = pred_probs.detach().cpu().numpy()

			for i in range(len(raw_items)):
				n_opts = num_options[i]
				pred = pred_probs_np[i][:n_opts]
				gold = labels[i][:n_opts]

				pred_norm = normalize_distribution(pred)
				gold_norm = normalize_distribution(gold)
				jsd = compute_jsd_score(pred_norm, gold_norm)
				emd = compute_emd_score(pred_norm, gold_norm)
				jsd_scores.append(jsd)
				emd_scores.append(emd)

				option_keys = parse_option_keys(raw_items[i]["options"][:n_opts])
				pred_dist = {
					key: float(pred_norm[idx]) for idx, key in enumerate(option_keys)
				}
				pred_answer = option_keys[int(np.argmax(pred_norm))] if n_opts > 0 else ""

				item_out = dict(raw_items[i])
				item_out["pred_answer"] = pred_answer
				item_out["pred_options_dist"] = pred_dist
				item_out["jsd"] = float(jsd)
				item_out["emd"] = float(emd)
				results.append(item_out)

	with open(output_path, "w", encoding="utf-8") as f:
		json.dump(results, f, ensure_ascii=False, indent=2)

	if results:
		logger.info("Output saved: %s", output_path)
		logger.info("Mean JSD: %.4f", float(np.mean(jsd_scores)))
		logger.info("Mean EMD: %.4f", float(np.mean(emd_scores)))


if __name__ == "__main__":
	main()
