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


#================================模型头定义================================
class DistributionPredictionModel(nn.Module):
    """
    基于 AutoModelForMultipleChoice 的粗粒度分布预测模型。
    """

    def __init__(self, model_name: str, num_classes: int = 3):
        super().__init__()
        self.model = AutoModelForMultipleChoice.from_pretrained(model_name)
        self.config = self.model.config
        self.num_classes = num_classes

    def enable_gradient_checkpointing(self):
        if hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        choice_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        model_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None:
            model_inputs["token_type_ids"] = token_type_ids

        outputs = self.model(**model_inputs)
        logits = outputs.logits

        mask_fill_value = torch.finfo(logits.dtype).min
        masked_logits = logits.masked_fill(choice_mask <= 0, mask_fill_value)
        probs = F.softmax(masked_logits, dim=-1)
        probs = probs * choice_mask
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        return logits, probs


#================================损失函数================================
class DistributionLoss(nn.Module):
    """
    分布损失函数。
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
        batch_size = pred_probs.size(0)

        mask = torch.zeros_like(pred_probs)
        for i, num_classes in enumerate(actual_num_classes):
            mask[i, :num_classes] = 1.0

        pred_probs = pred_probs.clamp(min=1e-8)
        target_probs = target_probs.clamp(min=1e-8)

        masked_pred = pred_probs * mask
        masked_pred_sum = masked_pred.sum(dim=1, keepdim=True).clamp(min=1e-8)
        normalized_pred = masked_pred / masked_pred_sum

        if self.loss_type == "jsd":
            return self._compute_jsd_loss(normalized_pred, target_probs, mask)
        if self.loss_type == "cross_entropy":
            return self._compute_cross_entropy(normalized_pred, target_probs, mask)
        return self._compute_kl_mse_loss(normalized_pred, target_probs, mask, batch_size)

    def _compute_kl_mse_loss(self, pred_probs, target_probs, mask, batch_size):
        pred_safe = pred_probs.clamp(min=1e-12)
        target_safe = target_probs.clamp(min=1e-12)

        kl_element = target_safe * (target_safe.log() - pred_safe.log())
        kl_loss = (kl_element * mask).sum() / batch_size

        valid_count = mask.sum().clamp(min=1.0)
        mse_loss = ((pred_probs - target_probs) ** 2 * mask).sum() / valid_count

        return self.kl_weight * kl_loss + self.mse_weight * mse_loss

    def _compute_jsd_loss(self, pred_probs, target_probs, mask):
        m_probs = 0.5 * (pred_probs + target_probs)
        m_probs = m_probs.clamp(min=1e-12)
        log_m = m_probs.log()

        def safe_kl(p, log_q):
            p_safe = p.clamp(min=1e-12)
            log_p_safe = p_safe.log()
            return p * (log_p_safe - log_q)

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
    actual_num_classes_list: List[int],
) -> Dict[str, float]:
    from collections import defaultdict

    jsd_scores = []
    emd_scores = []
    eps = 1e-12
    jsd_by_num_classes = defaultdict(list)

    for pred, label, num_classes in zip(predictions, labels, actual_num_classes_list):
        pred_probs = np.clip(np.asarray(pred[:num_classes], dtype=np.float64), 0.0, None)
        gold_probs = np.clip(np.asarray(label[:num_classes], dtype=np.float64), 0.0, None)

        pred_sum = pred_probs.sum()
        gold_sum = gold_probs.sum()
        if pred_sum <= 0 or gold_sum <= 0:
            continue

        pred_probs = pred_probs / max(pred_sum, eps)
        gold_probs = gold_probs / max(gold_sum, eps)

        jsd = 1.0 - distance.jensenshannon(gold_probs, pred_probs)
        if not np.isfinite(jsd):
            continue
        jsd_scores.append(jsd)
        jsd_by_num_classes[num_classes].append(jsd)

        emd = wasserstein_distance(gold_probs, pred_probs)
        if np.isfinite(emd):
            emd_scores.append(emd)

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
    logger.info("=" * 50)
    logger.info("训练数据示例:")
    logger.info("=" * 50)

    count = 0
    for batch in dataloader:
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
            logger.info(f"归一化后标签: {label[:actual_num_classes]}")

            count += 1


def print_prediction_examples(examples: List[Dict], logger: logging.Logger):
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

        eps = 1e-12
        pred_valid = np.clip(pred[:num_classes], 0.0, None)
        label_valid = np.clip(label[:num_classes], 0.0, None)
        pred_norm = pred_valid / max(pred_valid.sum(), eps)
        label_norm = label_valid / max(label_valid.sum(), eps)

        logger.info("真实分布 vs 预测分布:")
        for j in range(num_classes):
            class_name = class_names[j] if j < len(class_names) else f"类别{j + 1}"
            logger.info(f"  {class_name}: 真实={label_norm[j]:.4f}, 预测={pred_norm[j]:.4f}")

        jsd = 1.0 - distance.jensenshannon(label_norm, pred_norm)
        logger.info(f"JSD得分: {jsd:.4f}")
