
import logging
import os
from typing import Dict, List
import torch
import torch.nn as nn

from utils.myutils import compute_jsd_score, normalize_distribution, compute_emd_score


def load_encoder_from_full_checkpoint(model: nn.Module, checkpoint_dir: str, logger: logging.Logger):
    weight_path = os.path.join(checkpoint_dir, 'pytorch_model.bin')
    if not os.path.exists(weight_path):
        logger.warning(f"未找到 pytorch_model.bin: {weight_path}，跳过加载全参权重")
        return

    state = torch.load(weight_path, map_location='cpu')

    model_state_keys = set(model.encoder.state_dict().keys())
    candidate_prefixes = [
        '',
        'encoder.',
        'model.deberta.',
        'model.bert.',
        'model.roberta.',
        'model.encoder.',
    ]

    best_prefix = None
    best_state = {}
    best_hits = 0

    for prefix in candidate_prefixes:
        if prefix == '':
            candidate = state
        else:
            candidate = {
                k[len(prefix):]: v
                for k, v in state.items()
                if k.startswith(prefix)
            }

        hits = sum(1 for k in candidate.keys() if k in model_state_keys)
        if hits > best_hits:
            best_hits = hits
            best_prefix = prefix
            best_state = candidate

    if best_hits == 0:
        sample_keys = list(state.keys())[:12]
        logger.warning(
            "未能从 full checkpoint 中匹配到可加载的 encoder 权重，跳过加载；示例key: %s",
            sample_keys,
        )
        return

    missing, unexpected = model.encoder.load_state_dict(best_state, strict=False)
    logger.info(
        f"加载全参 encoder 权重完成，"
        f"prefix='{best_prefix}', 命中={best_hits}, missing={len(missing)}, unexpected={len(unexpected)}"
    )

    if missing:
        logger.warning(f"未加载的参数（前10个）: {missing[:10]}")


def print_training_examples(dataloader, num_examples: int, logger: logging.Logger):
    logger.info("=" * 50)
    logger.info("训练数据示例 (细粒度选项预测):")
    logger.info("=" * 50)

    idx_to_option = {i: chr(ord('A') + i) for i in range(26)}

    count = 0
    for batch in dataloader:
        raw_items = batch['raw_items']
        labels = batch['labels']
        num_options = batch['num_options']
        question_texts = batch['question_texts']
        option_texts = batch['option_texts']

        for i in range(len(raw_items)):
            if count >= num_examples:
                return

            item = raw_items[i]
            label = labels[i].numpy()
            n_opts = num_options[i]

            logger.info(f"\n--- 示例 {count + 1} ---")
            logger.info(f"ID: {item['id']}")
            logger.info(f"问题文本:\n{question_texts[i]}")
            logger.info(f"选项数量: {n_opts}")
            for j, option_text in enumerate(option_texts[i][:n_opts]):
                logger.info(f"选项 {idx_to_option[j]}: {option_text}")
            logger.info(f"目标分布: {dict(item['options_dist'])}")

            label_dist = {}
            for j in range(n_opts):
                opt_letter = idx_to_option[j]
                label_dist[opt_letter] = f"{label[j] * 100:.2f}%"
            logger.info(f"归一化后标签: {label_dist}")
            count += 1


def print_prediction_examples(examples: List[Dict], logger: logging.Logger):
    logger.info("=" * 50)
    logger.info("预测结果示例 (细粒度选项预测):")
    logger.info("=" * 50)

    idx_to_option = {i: chr(ord('A') + i) for i in range(26)}

    for i, example in enumerate(examples):
        item = example['raw_item']
        question_text = example['question_text']
        option_texts = example['option_texts']
        pred = example['prediction']
        label = example['label']
        n_opts = example['num_options']

        logger.info(f"\n--- 示例 {i + 1} ---")
        logger.info(f"ID: {item['id']}")
        logger.info(f"问题: {question_text[:200]}...")
        logger.info("真实分布 vs 预测分布:")

        pred_valid = normalize_distribution(pred[:n_opts])
        label_valid = normalize_distribution(label[:n_opts])

        for j in range(n_opts):
            opt_letter = idx_to_option[j]
            logger.info(f"  ({opt_letter}) {option_texts[j]}")
            logger.info(f"  ({opt_letter}): 真实={label_valid[j] * 100:.2f}%, 预测={pred_valid[j] * 100:.2f}%")

        jsd = compute_jsd_score(pred_valid, label_valid)
        emd = compute_emd_score(pred_valid, label_valid)
        logger.info(f"JSD得分: {jsd:.4f}, EMD: {emd:.4f}")
