from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class FineGrainedDataset(Dataset):
	"""
	细粒度分类数据集。

	将问题文本和选项文本组织成句对输入，并生成固定长度的概率分布标签。
	"""

	def __init__(
		self,
		data: List[Dict],
		tokenizer,
		max_length: int = 512,
		max_num_options: int = 10,
	):
		self.data = data
		self.tokenizer = tokenizer
		self.max_length = max_length
		self.max_num_options = max_num_options
		self.option_to_idx = {chr(ord('A') + i): i for i in range(26)}

	def __len__(self) -> int:
		return len(self.data)

	def _build_question_text(self, item: Dict) -> str:
		return f"{item['instruction']}{item['input']}".strip()

	def _build_option_texts(self, item: Dict) -> List[str]:
		return [option.strip() for option in item['options'][:self.max_num_options]]

	def _get_distribution(self, item: Dict) -> Tuple[np.ndarray, int]:
		options_dist = item['options_dist']
		num_options = min(len(item['options']), self.max_num_options)

		dist = np.zeros(self.max_num_options, dtype=np.float32)
		for opt_letter, prob in options_dist.items():
			idx = self.option_to_idx.get(opt_letter, -1)
			if 0 <= idx < self.max_num_options:
				dist[idx] = prob

		dist = np.nan_to_num(dist, nan=0.0, posinf=0.0, neginf=0.0)
		dist = np.clip(dist, a_min=0.0, a_max=None)

		valid_dist = dist[:num_options]
		valid_sum = valid_dist.sum()
		if num_options > 0:
			if valid_sum > 0:
				dist[:num_options] = valid_dist / valid_sum
			else:
				dist[:num_options] = 1.0 / num_options

		return dist, num_options

	def __getitem__(self, idx: int) -> Dict:
		item = self.data[idx]
		question_text = self._build_question_text(item)
		option_texts = self._build_option_texts(item)

		labels, num_options = self._get_distribution(item)

		sample = {
			'labels': torch.tensor(labels, dtype=torch.float32),
			'num_options': num_options,
			'question_text': question_text,
			'option_texts': option_texts,
			'raw_item': item,
		}

		return sample


class FineGrainedCollator:
	"""按 batch 动态 padding 句对输入，避免固定填充到 max_length。"""

	def __init__(self, tokenizer, max_length: int):
		self.tokenizer = tokenizer
		self.max_length = max_length

	def __call__(self, batch: List[Dict]) -> Dict:
		batch_size = len(batch)
		batch_num_options = max(item['num_options'] for item in batch)
		question_texts = [item['question_text'] for item in batch]
		option_texts = []
		flat_question_texts = []
		flat_option_texts = []
		padded_labels = []

		for item in batch:
			num_options = item['num_options']
			padded_option_texts = item['option_texts'][:num_options] + [''] * (batch_num_options - num_options)
			option_texts.append(padded_option_texts)
			flat_question_texts.extend([item['question_text']] * batch_num_options)
			flat_option_texts.extend(padded_option_texts)

			labels = torch.zeros(batch_num_options, dtype=torch.float32)
			labels[:num_options] = item['labels'][:num_options]
			padded_labels.append(labels)

		encoding = self.tokenizer(
			flat_question_texts,
			flat_option_texts,
			max_length=self.max_length,
			padding=True,
			truncation=True,
			return_tensors='pt',
		)

		seq_len = encoding['input_ids'].size(-1)
		input_ids = encoding['input_ids'].view(batch_size, batch_num_options, seq_len)
		attention_mask = encoding['attention_mask'].view(batch_size, batch_num_options, seq_len)
		labels = torch.stack(padded_labels)
		num_options = [item['num_options'] for item in batch]
		raw_items = [item['raw_item'] for item in batch]

		collated_batch = {
			'input_ids': input_ids,
			'attention_mask': attention_mask,
			'labels': labels,
			'num_options': num_options,
			'question_texts': question_texts,
			'option_texts': option_texts,
			'raw_items': raw_items,
		}

		if 'token_type_ids' in encoding:
			collated_batch['token_type_ids'] = encoding['token_type_ids'].view(batch_size, batch_num_options, seq_len)

		return collated_batch


def collate_fn(batch: List[Dict]) -> Dict:
	raise RuntimeError('请使用 FineGrainedCollator(tokenizer, max_length) 作为 collate_fn 以启用动态 padding')
