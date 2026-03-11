# -*- coding: utf-8 -*-

import logging
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import distance
from scipy.stats import wasserstein_distance
from torch.utils.data import Dataset
from transformers import AutoModelForMultipleChoice


#================================数据集定义================================
class CoarseGrainedDataset(Dataset):
    """
    粗粒度分类数据集。
    """

    def __init__(
        self,
        data: List[Dict],
        tokenizer,
        max_length: int = 512,
        num_classes: Optional[int] = None,
    ):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.num_classes = num_classes

    def __len__(self) -> int:
        return len(self.data)

    def _to_english_class(self, name: str) -> str:
        mapping = {
            "第一类": "Class 1",
            "第二类": "Class 2",
            "第三类": "Class 3",
            "第四类": "Class 4",
            "第五类": "Class 5",
        }
        return mapping.get(name, name)

    def _extract_option_key(self, option_text: str) -> Optional[str]:
        match = re.match(r"^\(?([A-Za-z])\)", option_text.strip())
        if match:
            return match.group(1)
        return None

    def _build_question_text(self, item: Dict) -> str:
        return f"{item['instruction']}{item['input']}".strip()

    def _build_choice_texts(self, item: Dict) -> Tuple[List[str], List[str]]:
        option_lookup = {}
        for option_text in item["options"]:
            option_key = self._extract_option_key(option_text)
            if option_key is not None:
                option_lookup[option_key] = option_text.strip()

        class_names = list(item["new_point"].keys())
        choice_texts = []

        for class_name in class_names:
            option_keys = item["new_point"].get(class_name, [])
            resolved_options = [option_lookup.get(option_key, str(option_key)) for option_key in option_keys]
            class_name_en = self._to_english_class(class_name)
            choice_texts.append(f"{class_name_en}: {' '.join(resolved_options)}".strip())

        return class_names, choice_texts

    def _get_distribution(self, item: Dict, class_names: List[str]) -> np.ndarray:
        new_options_dist = item["new_options_dist"]
        dist = np.zeros(len(class_names), dtype=np.float32)

        actual_num = len(class_names)
        for i, class_name in enumerate(class_names):
            dist[i] = new_options_dist.get(class_name, 0.0)

        if actual_num > 0:
            actual_sum = dist[:actual_num].sum()
            if actual_sum > 0:
                dist[:actual_num] = dist[:actual_num] / actual_sum

        return dist

    def __getitem__(self, idx: int) -> Dict:
        item = self.data[idx]

        question_text = self._build_question_text(item)
        class_names, choice_texts = self._build_choice_texts(item)
        actual_num_classes = len(class_names)

        labels = self._get_distribution(item, class_names)
        choice_mask = torch.ones(actual_num_classes, dtype=torch.float32)

        return {
            "labels": torch.tensor(labels, dtype=torch.float32),
            "actual_num_classes": actual_num_classes,
            "choice_mask": choice_mask,
            "question_text": question_text,
            "choice_texts": choice_texts,
            "class_names": class_names,
            "raw_item": item,
        }


#================================处理结果数据================================
class MultipleChoiceCollator:
    """在 batch 级别动态 padding，避免每个 choice 固定填充到 max_length。"""

    def __init__(self, tokenizer, max_length: int, num_classes: Optional[int] = None):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.num_classes = num_classes

    def __call__(self, batch: List[Dict]) -> Dict:
        batch_size = len(batch)
        batch_num_choices = max(item["actual_num_classes"] for item in batch)
        flat_questions = []
        flat_choices = []
        padded_labels = []
        padded_choice_masks = []
        padded_choice_texts = []

        for item in batch:
            actual_num_choices = item["actual_num_classes"]
            padding_choices = batch_num_choices - actual_num_choices
            batch_choice_texts = item["choice_texts"] + [""] * padding_choices

            flat_questions.extend([item["question_text"]] * batch_num_choices)
            flat_choices.extend(batch_choice_texts)
            padded_choice_texts.append(batch_choice_texts)

            labels = torch.zeros(batch_num_choices, dtype=torch.float32)
            labels[:actual_num_choices] = item["labels"]
            padded_labels.append(labels)

            choice_mask = torch.zeros(batch_num_choices, dtype=torch.float32)
            choice_mask[:actual_num_choices] = 1.0
            padded_choice_masks.append(choice_mask)

        encoding = self.tokenizer(
            flat_questions,
            flat_choices,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )

        seq_len = encoding["input_ids"].size(-1)
        input_ids = encoding["input_ids"].view(batch_size, batch_num_choices, seq_len)
        attention_mask = encoding["attention_mask"].view(batch_size, batch_num_choices, seq_len)
        token_type_ids = encoding.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.view(batch_size, batch_num_choices, seq_len)

        labels = torch.stack(padded_labels)
        choice_mask = torch.stack(padded_choice_masks)
        actual_num_classes = [item["actual_num_classes"] for item in batch]
        question_texts = [item["question_text"] for item in batch]
        choice_texts = padded_choice_texts
        class_names = [item["class_names"] for item in batch]
        raw_items = [item["raw_item"] for item in batch]

        collated = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "choice_mask": choice_mask,
            "actual_num_classes": actual_num_classes,
            "question_texts": question_texts,
            "choice_texts": choice_texts,
            "class_names": class_names,
            "raw_items": raw_items,
        }

        if token_type_ids is not None:
            collated["token_type_ids"] = token_type_ids

        return collated
