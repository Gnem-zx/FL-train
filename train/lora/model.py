import math
import inspect
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from scipy.spatial import distance
from scipy.stats import wasserstein_distance
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, T5EncoderModel

from utils.myutils import normalize_distribution, compute_jsd_score, compute_emd_score


class FineGrainedDistributionModel(nn.Module):
	"""基于 Transformer Encoder + LoRA 的细粒度选项分布预测模型。"""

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
		if self.config.model_type == 't5':
			if load_pretrained:
				self.encoder = T5EncoderModel.from_pretrained(model_name_or_path)
			else:
				self.encoder = T5EncoderModel(self.config)
			self.backbone_type = 't5_encoder'
		else:
			self.encoder = self._load_encoder_backbone(
				model_name_or_path=model_name_or_path,
				load_pretrained=load_pretrained,
			)
			self.backbone_type = 'auto_encoder'

		self.config = getattr(self.encoder, 'config', self.config)

		hidden_size = self._resolve_hidden_size(self.config, self.encoder)
		if hidden_size is None:
			raise ValueError('无法从模型配置中解析 hidden_size/d_model，无法构建分类头')

		self._encoder_accepts_token_type_ids = (
			'token_type_ids' in inspect.signature(self.encoder.forward).parameters
		)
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

	@staticmethod
	def _pick_int_config_value(config_obj: Any) -> Optional[int]:
		for attr_name in ('hidden_size', 'd_model', 'n_embd', 'dim', 'model_dim'):
			value = getattr(config_obj, attr_name, None)
			if isinstance(value, int):
				return value
		return None

	def _resolve_hidden_size(self, config_obj: Any, encoder: Optional[nn.Module]) -> Optional[int]:
		hidden_size = self._pick_int_config_value(config_obj)
		if hidden_size is not None:
			return hidden_size

		if hasattr(config_obj, 'get_text_config'):
			try:
				text_config = config_obj.get_text_config()
			except TypeError:
				text_config = None
			if text_config is not None:
				hidden_size = self._pick_int_config_value(text_config)
				if hidden_size is not None:
					return hidden_size

		for nested_config_name in ('text_config', 'language_config', 'llm_config', 'backbone_config'):
			nested_config = getattr(config_obj, nested_config_name, None)
			if nested_config is None:
				continue
			hidden_size = self._pick_int_config_value(nested_config)
			if hidden_size is not None:
				return hidden_size

		if encoder is not None and hasattr(encoder, 'get_input_embeddings'):
			embeddings = encoder.get_input_embeddings()
			if embeddings is not None:
				embedding_dim = getattr(embeddings, 'embedding_dim', None)
				if isinstance(embedding_dim, int):
					return embedding_dim
				weight = getattr(embeddings, 'weight', None)
				if weight is not None and len(weight.shape) >= 2:
					return int(weight.shape[-1])

		return None

	def _load_encoder_backbone(self, model_name_or_path: str, load_pretrained: bool) -> nn.Module:
		has_nested_text_config = getattr(self.config, 'text_config', None) is not None
		has_top_level_hidden_size = self._pick_int_config_value(self.config) is not None

		if has_nested_text_config and not has_top_level_hidden_size:
			try:
				if load_pretrained:
					causal_lm = AutoModelForCausalLM.from_pretrained(model_name_or_path)
				else:
					causal_lm = AutoModelForCausalLM.from_config(self.config)

				if hasattr(causal_lm, 'model'):
					return causal_lm.model
				if hasattr(causal_lm, 'get_encoder'):
					encoder = causal_lm.get_encoder()
					if isinstance(encoder, nn.Module):
						return encoder
				return causal_lm
			except Exception:
				pass

		if load_pretrained:
			return AutoModel.from_pretrained(model_name_or_path)
		return AutoModel.from_config(self.config)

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

	def enable_gradient_checkpointing(self, logger=None) -> bool:
		"""启用encoder梯度检查点，降低显存峰值。"""
		enabled = False
		if hasattr(self.encoder, "gradient_checkpointing_enable"):
			try:
				self.encoder.gradient_checkpointing_enable(
					gradient_checkpointing_kwargs={"use_reentrant": False}
				)
			except TypeError:
				self.encoder.gradient_checkpointing_enable()
			enabled = True

		if hasattr(self.encoder, "enable_input_require_grads"):
			self.encoder.enable_input_require_grads()

		if logger is not None:
			if enabled:
				logger.info("已启用 gradient checkpointing")
			else:
				logger.warning("当前encoder不支持 gradient checkpointing，跳过")

		return enabled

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

		encoder_inputs = {
			'input_ids': flat_input_ids,
			'attention_mask': flat_attention_mask,
		}
		if token_type_ids is not None and self._encoder_accepts_token_type_ids:
			encoder_inputs['token_type_ids'] = token_type_ids.view(batch_size * batch_num_options, seq_len)

		outputs = self.encoder(**encoder_inputs)

		# 对 DeBERTa/T5 统一使用 mask-mean pooling，避免依赖 [CLS] 语义。
		token_mask = flat_attention_mask.unsqueeze(-1).to(outputs.last_hidden_state.dtype)
		pooled_output = (outputs.last_hidden_state * token_mask).sum(dim=1)
		pooled_output = pooled_output / token_mask.sum(dim=1).clamp(min=1e-6)
		# 兼容 Qwen bf16 编码器 + float32 分类头，避免 LayerNorm dtype 冲突。
		classifier_dtype = next(self.classifier.parameters()).dtype
		pooled_output = pooled_output.to(classifier_dtype)
		logits = self.classifier(pooled_output).view(batch_size, batch_num_options)

		mask = None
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
	def _collect_linear_suffixes(module: nn.Module) -> List[str]:
		suffixes = set()
		for name, submodule in module.named_modules():
			if isinstance(submodule, nn.Linear) and name:
				suffixes.add(name.split('.')[-1])
		return sorted(suffixes)

	available_suffixes = _collect_linear_suffixes(model.encoder)
	configured_targets = list(config['lora_target_modules'])
	matched_targets = [name for name in configured_targets if name in available_suffixes]

	if not matched_targets:
		if model.config.model_type in {'t5', 'mt5'}:
			auto_targets = [name for name in ['q', 'k', 'v', 'o'] if name in available_suffixes]
		else:
			auto_targets = [
				name
				for name in ['query_proj', 'key_proj', 'value_proj', 'dense', 'q_proj', 'k_proj', 'v_proj', 'o_proj']
				if name in available_suffixes
			]

		if not auto_targets:
			raise ValueError(
				f"LoRA target_modules 与当前模型不匹配，且无法自动推断。"
				f"可用线性模块后缀: {available_suffixes[:20]}"
			)

		logger.warning(
			"配置中的 lora_target_modules=%s 在当前模型中未命中，已自动切换为: %s",
			configured_targets,
			auto_targets,
		)
		target_modules = auto_targets
	else:
		target_modules = configured_targets

	lora_config = LoraConfig(
		r=config['lora_r'],
		lora_alpha=config['lora_alpha'],
		lora_dropout=config['lora_dropout'],
		target_modules=target_modules,
		bias='none',
		task_type=TaskType.FEATURE_EXTRACTION,
	)

	logger.info("LoRA配置:")
	logger.info(f"  r: {config['lora_r']}")
	logger.info(f"  alpha: {config['lora_alpha']}")
	logger.info(f"  dropout: {config['lora_dropout']}")
	logger.info(f"  target_modules: {target_modules}")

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


#================================评估函数================================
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

		jsd = compute_jsd_score(pred[:num_options], label[:num_options])
		jsd_scores.append(jsd)
		jsd_by_num_options[num_options].append(jsd)

		emd_scores.append(compute_emd_score(pred[:num_options], label[:num_options]))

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
