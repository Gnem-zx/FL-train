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
from typing import Any, Dict, List, Optional, Tuple, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import distance
from scipy.stats import wasserstein_distance
from transformers import AutoModelForMultipleChoice


#================================模型头定义================================
class DistributionPredictionModel(nn.Module):
    """
    基于 AutoModelForMultipleChoice 的粗粒度分布预测模型。

    为什么这里使用 Multiple Choice 模型头：
    - 对于每个样本，粗粒度类别可以看成若干个候选 choice；
    - 每个 choice 都由同一个问题文本 + 一个类别描述文本组成；
    - Multiple Choice 天然适合对一组 choice 同时打分；
    - 我们再把这些分数归一化为概率分布，而不是只取 argmax。
    """

    def __init__(self, model_name: str, num_classes: int = 3):
        super().__init__()
        # 直接加载 Hugging Face 的多选模型。
        # 这里的 `num_classes` 主要作为兼容字段保留，实际前向时会按照
        # `choice_mask` 指定的有效类别数进行动态处理。
        self.model = AutoModelForMultipleChoice.from_pretrained(model_name)
        self.config = self.model.config
        self.num_classes = num_classes

    def enable_gradient_checkpointing(self):
        # 启用梯度检查点可以显著降低显存占用，代价是前向计算会在反向传播时重算一部分。
        # full_train.py 会按配置决定是否开启这一功能。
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
        model_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None:
            model_inputs["token_type_ids"] = token_type_ids

        # Hugging Face 的 Multiple Choice 模型会为每个 choice 产生一个分数。
        outputs = self.model(**model_inputs)
        logits = outputs.logits

        # `choice_mask` 来自 collator：
        # - 有效类别位置为 1
        # - padding 出来的伪类别位置为 0
        #
        # 这里先把无效位置填成当前 dtype 下尽量小的值，确保 softmax 后这些位置几乎为 0。
        mask_fill_value = torch.finfo(logits.dtype).min
        masked_logits = logits.masked_fill(choice_mask <= 0, mask_fill_value)

        # 在类别维度做 softmax，把 logits 变成概率。
        probs = F.softmax(masked_logits, dim=-1)

        # 再乘一次 mask，是为了数值上把 padding 位彻底清零，避免极端情况下残留非零值。
        probs = probs * choice_mask

        # 由于上一步把无效位直接乘成了 0，这里需要重新按“有效类别部分”归一化，
        # 保证每个样本的预测分布和为 1。
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        return logits, probs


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
def safe_normalize_distribution(probs: np.ndarray) -> np.ndarray:
    """
    安全地把任意数组转换为合法概率分布。

    处理策略：
    1. 转为 float64，提升评估阶段数值稳定性；
    2. 把 NaN / ±Inf 变为 0；
    3. 把负值截断到 0；
    4. 如果总和无效或 <= 0，则退化为均匀分布；
    5. 否则做标准归一化。

    这样做的目的是：评估阶段尽量不要因为个别异常值直接崩溃。
    """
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
    """
    计算 JSD 相似度分数。

    `scipy.spatial.distance.jensenshannon` 返回的是“距离”，值越小越相似；
    这里转成 `1 - distance`，得到“分数”，值越大表示越相似。
    """
    pred_probs = safe_normalize_distribution(pred_probs)
    gold_probs = safe_normalize_distribution(gold_probs)
    js_distance = distance.jensenshannon(gold_probs, pred_probs)
    if not np.isfinite(js_distance):
        return 0.0
    return float(1.0 - js_distance)


def compute_weighted_emd(pred_probs: np.ndarray, gold_probs: np.ndarray) -> float:
    """
    计算加权 EMD（Earth Mover's Distance）。

    这里的关键点是：
    - 不能把概率数组本身直接当作样本值传给 `wasserstein_distance`；
    - 正确做法是把“类别索引”看作离散 support，例如 [0, 1, 2, ...]；
    - 再把预测分布、真实分布分别作为这些位置上的权重。

    这样得到的距离才表示：
    “要把预测分布搬运成真实分布，需要跨类别索引移动多少质量”。
    """
    pred_probs = safe_normalize_distribution(pred_probs)
    gold_probs = safe_normalize_distribution(gold_probs)
    if pred_probs.size == 0:
        return 0.0

    # support 表示离散类别的位置索引：第 0 类、第 1 类、第 2 类……
    support = np.arange(len(pred_probs), dtype=np.float64)

    # 这里做 cast 只是为了兼容编辑器/类型检查器对 SciPy 签名的保守推断；
    # 运行时依然传入的是 ndarray。
    support_values = cast(Any, support)
    pred_weights = cast(Any, pred_probs.astype(np.float64, copy=False))
    gold_weights = cast(Any, gold_probs.astype(np.float64, copy=False))
    return float(
        wasserstein_distance(
            u_values=support_values,
            v_values=support_values,
            u_weights=pred_weights,
            v_weights=gold_weights,
        )
    )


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
        pred_probs = safe_normalize_distribution(pred[:num_classes])
        gold_probs = safe_normalize_distribution(label[:num_classes])

        jsd = safe_jsd_similarity(pred_probs, gold_probs)
        jsd_scores.append(jsd)
        jsd_by_num_classes[num_classes].append(jsd)

        emd = compute_weighted_emd(pred_probs, gold_probs)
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
        pred_norm = safe_normalize_distribution(pred[:num_classes])
        label_norm = safe_normalize_distribution(label[:num_classes])

        logger.info("真实分布 vs 预测分布:")
        for j in range(num_classes):
            class_name = class_names[j] if j < len(class_names) else f"类别{j + 1}"
            logger.info(f"  {class_name}: 真实={label_norm[j]:.4f}, 预测={pred_norm[j]:.4f}")

        # JSD 反映“整体分布形状是否接近”，EMD 反映“质量在类别轴上需要移动多远”。
        jsd = safe_jsd_similarity(pred_norm, label_norm)
        emd = compute_weighted_emd(pred_norm, label_norm)
        logger.info(f"JSD得分: {jsd:.4f}, EMD: {emd:.4f}")
