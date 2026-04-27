# -*- coding: utf-8 -*-

"""
`full` 训练使用的模型与评估逻辑。

这个文件主要包含四部分：
1. `DistributionPredictionModel`：把多选题模型头改造成“粗粒度类别分布预测器”。
2. `DistributionLoss`：对预测分布和目标分布计算损失。
3. 一组评估函数：负责安全归一化、JSD/EMD 计算以及批量指标汇总。
4. 两个日志打印函数：帮助在训练/测试阶段观察样本与预测结果。

这里的核心思想是：
- 一个样本会对应若干个“粗粒度类别 choice”；
- 模型输出每个 choice 的 logits；
- 再在有效类别范围内做 softmax，得到一个概率分布；
- 最终用分布损失和分布指标来训练/评估。
"""

import logging
import inspect
from typing import Any, Dict, List, Optional, Tuple, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForMultipleChoice,
    T5EncoderModel,
)

from utils.myutils import compute_jsd_score, compute_emd_score, normalize_distribution


#================================模型头定义================================
class DistributionPredictionModel(nn.Module):
    """
    粗粒度分布预测模型。

    默认使用 AutoModelForMultipleChoice（适配 DeBERTa/BERT 等）。
    当 backbone 不支持 MultipleChoice（如 T5）时，自动切换到
    "编码器 + 线性打分头" 的实现。

    为什么这里可以统一成“按 choice 打分再 softmax”：
    - 对于每个样本，粗粒度类别可以看成若干个候选 choice；
    - 每个 choice 都由同一个问题文本 + 一个类别描述文本组成；
    - 无论是 MultipleChoice 头还是编码器打分头，最终都输出每个 choice 的分数；
    - 再在有效类别上 softmax 得到预测分布。
    """

    def __init__(self, model_name: str, num_classes: int = 3):
        super().__init__()
        # `num_classes` 仅作为兼容字段保留，实际按 choice_mask 动态生效。
        self.num_classes = num_classes
        self.config = AutoConfig.from_pretrained(model_name)

        self.model: Optional[nn.Module] = None
        self.encoder: Optional[nn.Module] = None
        self.dropout: Optional[nn.Dropout] = None
        self.classifier: Optional[nn.Linear] = None
        self.backbone_type = ""
        self.fallback_reason = ""
        self._multiple_choice_accepts_token_type_ids = False
        self._encoder_accepts_token_type_ids = False

        # T5 不提供 MultipleChoice 头，直接走 encoder 打分分支。
        if self.config.model_type == "t5":
            self._init_encoder_scorer(model_name)
        else:
            try:
                self.model = AutoModelForMultipleChoice.from_pretrained(model_name)
                self.config = self.model.config
                self.backbone_type = "multiple_choice"
                self._multiple_choice_accepts_token_type_ids = (
                    "token_type_ids" in inspect.signature(self.model.forward).parameters
                )
            except ValueError as exc:
                self._init_encoder_scorer(model_name, fallback_reason=str(exc))

    @staticmethod
    def _pick_int_config_value(config_obj: Any) -> Optional[int]:
        for attr_name in ("hidden_size", "d_model", "n_embd", "dim", "model_dim"):
            value = getattr(config_obj, attr_name, None)
            if isinstance(value, int):
                return value
        return None

    def _resolve_hidden_size(self, config_obj: Any, encoder: Optional[nn.Module]) -> Optional[int]:
        hidden_size = self._pick_int_config_value(config_obj)
        if hidden_size is not None:
            return hidden_size

        if hasattr(config_obj, "get_text_config"):
            try:
                text_config = config_obj.get_text_config()
            except TypeError:
                text_config = None
            if text_config is not None:
                hidden_size = self._pick_int_config_value(text_config)
                if hidden_size is not None:
                    return hidden_size

        for nested_config_name in ("text_config", "language_config", "llm_config", "backbone_config"):
            nested_config = getattr(config_obj, nested_config_name, None)
            if nested_config is None:
                continue
            hidden_size = self._pick_int_config_value(nested_config)
            if hidden_size is not None:
                return hidden_size

        if encoder is not None and hasattr(encoder, "get_input_embeddings"):
            embeddings = encoder.get_input_embeddings()
            if embeddings is not None:
                embedding_dim = getattr(embeddings, "embedding_dim", None)
                if isinstance(embedding_dim, int):
                    return embedding_dim
                weight = getattr(embeddings, "weight", None)
                if weight is not None and len(weight.shape) >= 2:
                    return int(weight.shape[-1])

        return None

    def _load_encoder_backbone(self, model_name: str) -> nn.Module:
        has_nested_text_config = getattr(self.config, "text_config", None) is not None
        has_top_level_hidden_size = self._pick_int_config_value(self.config) is not None

        # 多模态壳配置（如 Qwen3.5）在 AutoModel 下可能触发权重前缀错配，优先走 CausalLM 再提取文本骨干。
        if has_nested_text_config and not has_top_level_hidden_size:
            try:
                causal_lm = AutoModelForCausalLM.from_pretrained(model_name)
                if hasattr(causal_lm, "model"):
                    return cast(nn.Module, causal_lm.model)
                if hasattr(causal_lm, "get_encoder"):
                    encoder = causal_lm.get_encoder()
                    if isinstance(encoder, nn.Module):
                        return encoder
                return cast(nn.Module, causal_lm)
            except Exception:
                pass

        return AutoModel.from_pretrained(model_name)

    def _init_encoder_scorer(self, model_name: str, fallback_reason: str = ""):
        if self.config.model_type == "t5":
            self.encoder = T5EncoderModel.from_pretrained(model_name)
        else:
            self.encoder = self._load_encoder_backbone(model_name)

        self.config = getattr(self.encoder, "config", self.config)
        self.backbone_type = "encoder_scorer"
        self.fallback_reason = fallback_reason

        hidden_size = self._resolve_hidden_size(self.config, self.encoder)
        if hidden_size is None:
            raise ValueError("无法从模型配置中解析 hidden_size/d_model，无法构建打分头")

        dropout_prob = float(
            getattr(self.config, "hidden_dropout_prob", getattr(self.config, "dropout_rate", 0.1))
        )
        self.dropout = nn.Dropout(dropout_prob)
        self.classifier = nn.Linear(hidden_size, 1)
        self._encoder_accepts_token_type_ids = (
            "token_type_ids" in inspect.signature(self.encoder.forward).parameters
        )

    def enable_gradient_checkpointing(self):
        # 启用梯度检查点可以显著降低显存占用，代价是前向计算会在反向传播时重算一部分。
        # full_train.py 会按配置决定是否开启这一功能。
        target_model = self.model if self.backbone_type == "multiple_choice" else self.encoder
        if target_model is not None and hasattr(target_model, "gradient_checkpointing_enable"):
            try:
                target_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                target_model.gradient_checkpointing_enable()

    def _apply_choice_mask_and_softmax(
        self,
        logits: torch.Tensor,
        choice_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mask_fill_value = torch.finfo(logits.dtype).min
        masked_logits = logits.masked_fill(choice_mask <= 0, mask_fill_value)
        probs = F.softmax(masked_logits, dim=-1)
        probs = probs * choice_mask
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        return logits, probs

    def _forward_multiple_choice(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        choice_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.model is None:
            raise RuntimeError("multiple_choice 分支未正确初始化")

        model_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None and self._multiple_choice_accepts_token_type_ids:
            model_inputs["token_type_ids"] = token_type_ids

        outputs = self.model(**model_inputs)
        logits = outputs.logits
        return self._apply_choice_mask_and_softmax(logits, choice_mask)

    def _forward_encoder_scorer(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        choice_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.encoder is None or self.classifier is None or self.dropout is None:
            raise RuntimeError("encoder_scorer 分支未正确初始化")

        batch_size, num_choices, seq_len = input_ids.shape
        flat_input_ids = input_ids.view(batch_size * num_choices, seq_len)
        flat_attention_mask = attention_mask.view(batch_size * num_choices, seq_len)

        encoder_inputs: Dict[str, torch.Tensor] = {
            "input_ids": flat_input_ids,
            "attention_mask": flat_attention_mask,
        }
        if token_type_ids is not None and self._encoder_accepts_token_type_ids:
            encoder_inputs["token_type_ids"] = token_type_ids.view(batch_size * num_choices, seq_len)

        outputs = self.encoder(**encoder_inputs)
        last_hidden = getattr(outputs, "last_hidden_state", None)
        if last_hidden is None:
            hidden_states = getattr(outputs, "hidden_states", None)
            if hidden_states:
                last_hidden = hidden_states[-1]
        if last_hidden is None:
            raise RuntimeError("encoder 输出中缺少 last_hidden_state，无法进行均值池化打分")

        # 对不同 backbone 统一使用 attention-mask 下的均值池化，避免依赖 [CLS] 语义。
        token_mask = flat_attention_mask.unsqueeze(-1).to(last_hidden.dtype)
        pooled = (last_hidden * token_mask).sum(dim=1) / token_mask.sum(dim=1).clamp(min=1e-6)
        pooled = pooled.to(self.classifier.weight.dtype)

        logits = self.classifier(self.dropout(pooled)).view(batch_size, num_choices)
        return self._apply_choice_mask_and_softmax(logits, choice_mask)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        choice_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播。

        参数张量通常具有如下形状：
        - input_ids:      [batch_size, num_choices, seq_len]
        - attention_mask: [batch_size, num_choices, seq_len]
        - choice_mask:    [batch_size, num_choices]

        返回：
        - logits: [batch_size, num_choices]
        - probs:  [batch_size, num_choices]，且只在有效类别上归一化为 1
        """
        if self.backbone_type == "multiple_choice":
            return self._forward_multiple_choice(
                input_ids=input_ids,
                attention_mask=attention_mask,
                choice_mask=choice_mask,
                token_type_ids=token_type_ids,
            )
        return self._forward_encoder_scorer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            choice_mask=choice_mask,
            token_type_ids=token_type_ids,
        )


#================================损失函数================================
class DistributionLoss(nn.Module):
    """
    分布损失函数。

    支持三种训练目标：
    - `kl_mse`：同时约束分布形状（KL）和逐项数值误差（MSE）
    - `jsd`：直接优化 Jensen-Shannon Divergence
    - `cross_entropy`：把目标分布当作软标签，计算交叉熵
    """

    def __init__(self, loss_type: str = "kl_mse", kl_weight: float = 1.0, mse_weight: float = 0.5):
        super().__init__()
        self.loss_type = loss_type
        self.kl_weight = kl_weight
        self.mse_weight = mse_weight

    def forward(
        self,
        pred_probs: torch.Tensor,
        target_probs: torch.Tensor,
        actual_num_classes: List[int],
    ) -> torch.Tensor:
        """
        根据 batch 内每个样本的真实类别数，构造 mask 后再计算损失。

        这里必须重新构造 mask，是因为一个 batch 内不同样本的类别数可能不同，
        collator 会按当前 batch 的最大类别数进行 padding。
        因此损失函数只能在每条样本的有效类别范围内计算，不能把 padding 位算进去。
        """
        batch_size = pred_probs.size(0)

        # mask 形状与 pred_probs 一致：有效类别位置为 1，padding 位置为 0。
        mask = torch.zeros_like(pred_probs)
        for i, num_classes in enumerate(actual_num_classes):
            mask[i, :num_classes] = 1.0

        # clamp 的目的：
        # - 避免后续 log(0)
        # - 降低数值下溢/极小概率带来的不稳定
        pred_probs = pred_probs.clamp(min=1e-8)
        target_probs = target_probs.clamp(min=1e-8)

        # 再次显式只保留有效类别，并重新归一化，确保输入损失函数的是“合法分布”。
        masked_pred = pred_probs * mask
        masked_pred_sum = masked_pred.sum(dim=1, keepdim=True).clamp(min=1e-8)
        normalized_pred = masked_pred / masked_pred_sum

        # 根据配置选择不同的分布损失。
        if self.loss_type == "jsd":
            return self._compute_jsd_loss(normalized_pred, target_probs, mask)
        if self.loss_type == "cross_entropy":
            return self._compute_cross_entropy(normalized_pred, target_probs, mask)
        return self._compute_kl_mse_loss(normalized_pred, target_probs, mask, batch_size)

    def _compute_kl_mse_loss(self, pred_probs, target_probs, mask, batch_size):
        # 再做一次更严格的 clamp，专门服务于 log 运算。
        pred_safe = pred_probs.clamp(min=1e-12)
        target_safe = target_probs.clamp(min=1e-12)

        # KL(target || pred)：目标分布作为“参照分布”，衡量预测分布偏离目标分布的程度。
        kl_element = target_safe * (target_safe.log() - pred_safe.log())
        kl_loss = (kl_element * mask).sum() / batch_size

        # MSE 只在有效类别位置计算，并按有效类别总数平均。
        valid_count = mask.sum().clamp(min=1.0)
        mse_loss = ((pred_probs - target_probs) ** 2 * mask).sum() / valid_count

        # 最终损失是 KL 与 MSE 的加权和。
        return self.kl_weight * kl_loss + self.mse_weight * mse_loss

    def _compute_jsd_loss(self, pred_probs, target_probs, mask):
        # JSD 的中间分布 m = 0.5 * (p + q)。
        m_probs = 0.5 * (pred_probs + target_probs)
        m_probs = m_probs.clamp(min=1e-12)
        log_m = m_probs.log()

        def safe_kl(p, log_q):
            # 使用安全版本的 KL 计算，避免 p 中出现 0 时直接触发数值问题。
            p_safe = p.clamp(min=1e-12)
            log_p_safe = p_safe.log()
            return p * (log_p_safe - log_q)

        # JSD = 0.5 * KL(p || m) + 0.5 * KL(q || m)
        kl_p_m_element = safe_kl(pred_probs, log_m) * mask
        kl_q_m_element = safe_kl(target_probs, log_m) * mask
        jsd_val = 0.5 * (kl_p_m_element.sum(dim=1) + kl_q_m_element.sum(dim=1))

        # 对 batch 中所有样本取均值。
        return jsd_val.mean()

    def _compute_cross_entropy(self, pred_probs, target_probs, mask):
        # 这里是“软标签交叉熵”：target_probs 不是单一类别，而是一整个目标分布。
        log_pred = pred_probs.clamp(min=1e-12).log()
        return -(target_probs * log_pred * mask).sum() / pred_probs.size(0)


#================================评估函数================================

def compute_metrics(
    predictions: List[np.ndarray],
    labels: List[np.ndarray],
    actual_num_classes_list: List[int],
) -> Dict[str, float]:
    """
    计算整个数据集上的聚合指标。

    注意：
    - `predictions` / `labels` 里的每个数组通常已经被 padding 过；
    - 但每个样本真实的类别数不同，因此必须用 `actual_num_classes_list`
      截断到有效范围后再计算指标；
    - 否则会把 padding 位也算进去，导致指标失真。
    """
    from collections import defaultdict

    jsd_scores = []
    emd_scores = []

    # 额外按类别数分桶统计，方便观察“2 类样本”“3 类样本”等不同难度下的表现。
    jsd_by_num_classes = defaultdict(list)

    for pred, label, num_classes in zip(predictions, labels, actual_num_classes_list):
        # 只截取当前样本真实存在的类别部分，再做安全归一化。
        jsd = compute_jsd_score(pred[:num_classes], label[:num_classes])
        jsd_scores.append(jsd)
        jsd_by_num_classes[num_classes].append(jsd)

        emd = compute_emd_score(pred[:num_classes], label[:num_classes])
        if np.isfinite(emd):
            emd_scores.append(emd)

    # 如果某个列表为空，则返回 0.0，避免 np.mean / np.std 对空列表报 warning 或产生 NaN。
    metrics = {
        "jsd": float(np.mean(jsd_scores)) if jsd_scores else 0.0,
        "emd": float(np.mean(emd_scores)) if emd_scores else 0.0,
        "jsd_std": float(np.std(jsd_scores)) if jsd_scores else 0.0,
        "emd_std": float(np.std(emd_scores)) if emd_scores else 0.0,
    }

    for num_classes in sorted(jsd_by_num_classes.keys()):
        scores = jsd_by_num_classes[num_classes]
        metrics[f"jsd_{num_classes}class"] = float(np.mean(scores)) if scores else 0.0

    return metrics


#================================打印示例================================
def print_training_examples(dataloader, tokenizer, num_examples: int, logger: logging.Logger):
    """
    打印训练样本示例，帮助确认：
    - question 文本是否拼接正确；
    - 粗粒度类别和选项文本是否对齐；
    - 标签分布是否符合预期。

    注意：
    - 这里的 `tokenizer` 当前函数体内没有直接使用，保留它主要是为了和调用侧接口兼容。
    """
    logger.info("=" * 50)
    logger.info("训练数据示例:")
    logger.info("=" * 50)

    count = 0
    for batch in dataloader:
        # 这些字段都由 dataset/collator 预先整理好，便于直接打印检查。
        raw_items = batch["raw_items"]
        labels = batch["labels"]
        question_texts = batch["question_texts"]
        choice_texts = batch["choice_texts"]
        class_names_list = batch["class_names"]

        for i in range(len(raw_items)):
            if count >= num_examples:
                return

            item = raw_items[i]
            label = labels[i].numpy()
            actual_num_classes = len(class_names_list[i])

            logger.info(f"\n--- 示例 {count + 1} ---")
            logger.info(f"ID: {item['id']}")
            logger.info(f"Question:\n{question_texts[i]}")
            logger.info("Choices:")
            for class_name, choice_text in zip(class_names_list[i], choice_texts[i][:actual_num_classes]):
                logger.info(f"  {class_name}: {choice_text}")
            logger.info(f"粗粒度分类: {item['new_point']}")
            logger.info(f"目标分布: {dict(item['new_options_dist'])}")

            # 这里只打印有效类别范围内的标签，避免把 batch padding 的 0 一起打出来造成误解。
            logger.info(f"归一化后标签: {label[:actual_num_classes]}")

            count += 1


def print_prediction_examples(examples: List[Dict], logger: logging.Logger):
    """
    打印预测结果示例。

    这个函数主要用于人工排查：
    - 预测分布是否偏向某个类别；
    - 是否和真实分布趋势一致；
    - 单样本上的 JSD / EMD 是否符合直觉。
    """
    logger.info("=" * 50)
    logger.info("预测结果示例:")
    logger.info("=" * 50)

    for i, example in enumerate(examples):
        item = example["raw_item"]
        question_text = example["question_text"]
        choice_texts = example["choice_texts"]
        class_names = example["class_names"]
        pred = example["prediction"]
        label = example["label"]
        num_classes = example["actual_num_classes"]

        logger.info(f"\n--- 示例 {i + 1} ---")
        logger.info(f"ID: {item['id']}")
        logger.info(f"Question: {question_text}")
        logger.info("Choices:")
        for class_name, choice_text in zip(class_names, choice_texts[:num_classes]):
            logger.info(f"  {class_name}: {choice_text}")
        logger.info(f"粗粒度分类: {item['new_point']}")

        # 预测值和标签值都只取有效类别部分，再做安全归一化，保证示例日志与聚合评估口径一致。
        pred_norm = normalize_distribution(pred[:num_classes])
        label_norm = normalize_distribution(label[:num_classes])

        logger.info("真实分布 vs 预测分布:")
        for j in range(num_classes):
            class_name = class_names[j] if j < len(class_names) else f"类别{j + 1}"
            logger.info(f"  {class_name}: 真实={label_norm[j]:.4f}, 预测={pred_norm[j]:.4f}")

        # JSD 反映“整体分布形状是否接近”，EMD 反映“质量在类别轴上需要移动多远”。
        jsd = compute_jsd_score(pred_norm, label_norm)
        emd = compute_emd_score(pred_norm, label_norm)
        logger.info(f"JSD得分: {jsd:.4f}, EMD: {emd:.4f}")
