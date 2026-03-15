import math
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from scipy.spatial import distance
from scipy.stats import wasserstein_distance
from transformers import AutoConfig, AutoModel


class FineGrainedDistributionModel(nn.Module):
	"""基于 DeBERTa + LoRA 的细粒度选项分布预测模型。"""

	def __init__(
		self,
		model_name_or_path: str,
		max_num_options: int = 10,
		dropout: float = 0.1,
		load_pretrained: bool = True,
		temperature: float = 1.0,
		classifier_hidden_dim: int = 256,
		temperature_min: float = 0.2,
		temperature_max: float = 5.0,
	):
		super().__init__()

		self.config = AutoConfig.from_pretrained(model_name_or_path)
		if load_pretrained:
			self.encoder = AutoModel.from_pretrained(model_name_or_path)
		else:
			self.encoder = AutoModel.from_config(self.config)

		hidden_size = self.config.hidden_size
		self.classifier = nn.Sequential(
			nn.LayerNorm(hidden_size),
			nn.Dropout(dropout),
			nn.Linear(hidden_size, classifier_hidden_dim),
			nn.GELU(),
			nn.Dropout(dropout),
			nn.Linear(classifier_hidden_dim, 1),
		)

		self.max_num_options = max_num_options
		self.classifier_hidden_dim = classifier_hidden_dim
		self.temperature_min = temperature_min
		self.temperature_max = max(temperature_max, temperature_min + 1e-6)

		initial_temperature = min(max(temperature, self.temperature_min + 1e-4), self.temperature_max - 1e-4)
		initial_ratio = (initial_temperature - self.temperature_min) / (self.temperature_max - self.temperature_min)
		initial_logit = math.log(initial_ratio / (1.0 - initial_ratio))
		self.register_buffer('default_temperature_logit', torch.tensor(initial_logit, dtype=torch.float32))
		self.temperature_logit = nn.Parameter(torch.tensor(initial_logit, dtype=torch.float32))
		self.logit_mask_fill_value = -1e4

	def stabilize_temperature_(self):
		with torch.no_grad():
			if not torch.isfinite(self.temperature_logit).all():
				self.temperature_logit.copy_(self.default_temperature_logit)
			else:
				self.temperature_logit.clamp_(-10.0, 10.0)

	@property
	def temperature(self) -> torch.Tensor:
		temperature_logit = torch.nan_to_num(
			self.temperature_logit,
			nan=float(self.default_temperature_logit.item()),
			posinf=10.0,
			neginf=-10.0,
		)
		temperature_logit = temperature_logit.clamp(-10.0, 10.0)
		return self.temperature_min + (self.temperature_max - self.temperature_min) * torch.sigmoid(temperature_logit)

	def get_temperature_value(self) -> float:
		return float(self.temperature.detach().cpu().item())

	def forward(
		self,
		input_ids: torch.Tensor,
		attention_mask: torch.Tensor,
		token_type_ids: Optional[torch.Tensor] = None,
		num_options: Optional[List[int]] = None,
	) -> torch.Tensor:
		batch_size, batch_num_options, seq_len = input_ids.shape
		flat_input_ids = input_ids.view(batch_size * batch_num_options, seq_len)
		flat_attention_mask = attention_mask.view(batch_size * batch_num_options, seq_len)
		flat_token_type_ids = None
		if token_type_ids is not None:
			flat_token_type_ids = token_type_ids.view(batch_size * batch_num_options, seq_len)

		outputs = self.encoder(
			input_ids=flat_input_ids,
			attention_mask=flat_attention_mask,
			token_type_ids=flat_token_type_ids,
		)

		cls_output = outputs.last_hidden_state[:, 0, :]
		logits = self.classifier(cls_output).view(batch_size, batch_num_options)

		if num_options is not None:
			mask = torch.zeros_like(logits)
			for i, n in enumerate(num_options):
				mask[i, :n] = 1.0
			logits = logits.masked_fill(mask == 0, self.logit_mask_fill_value)

		logits = torch.nan_to_num(logits, nan=0.0, posinf=1e4, neginf=self.logit_mask_fill_value)
		logits = logits / self.temperature
		probs = F.softmax(logits, dim=-1)
		if num_options is not None:
			probs = probs * mask
			probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
		probs = torch.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
		return probs


def apply_lora(model: FineGrainedDistributionModel, config: Dict, logger) -> FineGrainedDistributionModel:
	lora_config = LoraConfig(
		r=config['lora_r'],
		lora_alpha=config['lora_alpha'],
		lora_dropout=config['lora_dropout'],
		target_modules=config['lora_target_modules'],
		bias='none',
		task_type=TaskType.FEATURE_EXTRACTION,
	)

	logger.info("LoRA配置:")
	logger.info(f"  r: {config['lora_r']}")
	logger.info(f"  alpha: {config['lora_alpha']}")
	logger.info(f"  dropout: {config['lora_dropout']}")
	logger.info(f"  target_modules: {config['lora_target_modules']}")

	model.encoder = get_peft_model(model.encoder, lora_config)
	model.encoder.print_trainable_parameters()
	return model


def get_prediction_head_state(model: FineGrainedDistributionModel) -> Dict[str, torch.Tensor]:
	return {
		'classifier_state_dict': model.classifier.state_dict(),
		'temperature_logit': model.temperature_logit.detach().cpu(),
	}


def load_prediction_head_state(model: FineGrainedDistributionModel, state: Dict[str, torch.Tensor]):
	if 'classifier_state_dict' in state:
		model.classifier.load_state_dict(state['classifier_state_dict'])
		temperature_logit = state.get('temperature_logit')
		if temperature_logit is not None:
			model.temperature_logit.data.copy_(temperature_logit.to(dtype=model.temperature_logit.dtype))
		return

	model.classifier.load_state_dict(state)


class FineGrainedDistributionLoss(nn.Module):
	"""细粒度分布损失函数。"""

	def __init__(self, loss_type: str = 'kl_mse', kl_weight: float = 1.0, mse_weight: float = 0.5):
		super().__init__()
		self.loss_type = loss_type
		self.kl_weight = kl_weight
		self.mse_weight = mse_weight

	def forward(
		self,
		pred_probs: torch.Tensor,
		target_probs: torch.Tensor,
		num_options: List[int],
	) -> torch.Tensor:
		mask = torch.zeros_like(pred_probs)
		for i, n in enumerate(num_options):
			mask[i, :n] = 1.0

		pred_probs = pred_probs.clamp(min=1e-12)
		target_probs = target_probs.clamp(min=1e-12)

		masked_pred = pred_probs * mask
		masked_pred_sum = masked_pred.sum(dim=1, keepdim=True).clamp(min=1e-12)
		normalized_pred = (masked_pred / masked_pred_sum).clamp(min=1e-12)

		if self.loss_type == 'jsd':
			return self._compute_jsd_loss(normalized_pred, target_probs, mask)
		if self.loss_type == 'cross_entropy':
			return self._compute_cross_entropy(normalized_pred, target_probs, mask)
		return self._compute_kl_mse_loss(normalized_pred, target_probs, mask)

	def _compute_kl_mse_loss(self, pred_probs, target_probs, mask):
		batch_size = pred_probs.size(0)
		kl_element = target_probs * (target_probs.log() - pred_probs.log()) * mask
		kl_loss = kl_element.sum() / batch_size
		valid_count = mask.sum().clamp(min=1.0)
		mse_loss = ((pred_probs - target_probs) ** 2 * mask).sum() / valid_count
		return self.kl_weight * kl_loss + self.mse_weight * mse_loss

	def _compute_jsd_loss(self, pred_probs, target_probs, mask):
		m_probs = 0.5 * (pred_probs + target_probs)
		m_probs = m_probs.clamp(min=1e-12)
		log_m = m_probs.log()

		def safe_kl(p, log_q):
			p_safe = p.clamp(min=1e-12)
			return p * (p_safe.log() - log_q)

		kl_p_m_element = safe_kl(pred_probs, log_m) * mask
		kl_q_m_element = safe_kl(target_probs, log_m) * mask
		jsd_val = 0.5 * (kl_p_m_element.sum(dim=1) + kl_q_m_element.sum(dim=1))
		return jsd_val.mean()

	def _compute_cross_entropy(self, pred_probs, target_probs, mask):
		log_pred = pred_probs.clamp(min=1e-12).log()
		return -(target_probs * log_pred * mask).sum() / pred_probs.size(0)


def compute_weighted_emd(pred_probs: np.ndarray, gold_probs: np.ndarray) -> float:
	pred_probs = safe_normalize_distribution(pred_probs)
	gold_probs = safe_normalize_distribution(gold_probs)
	if pred_probs.size == 0:
		return 0.0
	support = np.arange(len(pred_probs), dtype=np.float64)
	return float(
		wasserstein_distance(
			u_values=support,
			v_values=support,
			u_weights=pred_probs.astype(np.float64, copy=False),
			v_weights=gold_probs.astype(np.float64, copy=False),
		)
	)


def safe_normalize_distribution(probs: np.ndarray) -> np.ndarray:
	probs = np.asarray(probs, dtype=np.float64)
	if probs.size == 0:
		return probs
	probs = np.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
	probs = np.clip(probs, a_min=0.0, a_max=None)
	total = probs.sum()
	if not np.isfinite(total) or total <= 0:
		return np.full(probs.shape, 1.0 / probs.size, dtype=np.float64)
	return probs / total


def safe_jsd_similarity(pred_probs: np.ndarray, gold_probs: np.ndarray) -> float:
	pred_probs = safe_normalize_distribution(pred_probs)
	gold_probs = safe_normalize_distribution(gold_probs)
	js_distance = distance.jensenshannon(gold_probs, pred_probs)
	if not np.isfinite(js_distance):
		return 0.0
	return float(1.0 - js_distance)


def compute_metrics(
	predictions: List[np.ndarray],
	labels: List[np.ndarray],
	num_options_list: List[int],
) -> Dict[str, float]:
	from collections import defaultdict

	jsd_scores = []
	emd_scores = []
	jsd_by_num_options = defaultdict(list)

	for pred, label, num_options in zip(predictions, labels, num_options_list):
		pred_probs = safe_normalize_distribution(pred[:num_options])
		gold_probs = safe_normalize_distribution(label[:num_options])

		jsd = safe_jsd_similarity(pred_probs, gold_probs)
		jsd_scores.append(jsd)
		jsd_by_num_options[num_options].append(jsd)

		emd_scores.append(compute_weighted_emd(pred_probs, gold_probs))

	metrics = {
		'jsd': float(np.mean(jsd_scores)),
		'emd': float(np.mean(emd_scores)),
		'jsd_std': float(np.std(jsd_scores)),
		'emd_std': float(np.std(emd_scores)),
	}

	for num_options in sorted(jsd_by_num_options.keys()):
		scores = jsd_by_num_options[num_options]
		metrics[f'jsd_{num_options}opts'] = float(np.mean(scores))

	return metrics
