# -*- coding: utf-8 -*-

import json
import logging
import os
import random
from datetime import datetime
from typing import Dict, List

import numpy as np
import torch
from scipy.spatial import distance
from scipy.stats import wasserstein_distance


def set_seed(seed: int):
    """
    设置随机种子以确保实验可复现。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logger(output_dir: str) -> logging.Logger:
    """
    设置日志记录器，同时输出到控制台和文件。
    """

    class ColorFormatter(logging.Formatter):
        """为不同日志等级添加 ANSI 颜色。"""

        def __init__(self, *args, color_map=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.color_map = color_map or {}

        def format(self, record):
            message = super().format(record)
            color = self.color_map.get(record.levelno, "")
            reset = "\033[0m"
            return f"{color}{message}{reset}" if color else message

    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%m%d%H%M")
    log_file = os.path.join(output_dir, f"training_log_{timestamp}.log")

    logger = logging.getLogger("full_train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.INFO)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    base_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    color_map = {
        logging.DEBUG: "\033[36m",
        logging.INFO: "\033[32m",
        logging.WARNING: "\033[33m",
        logging.ERROR: "\033[31m",
        logging.CRITICAL: "\033[41m",
    }
    color_formatter = ColorFormatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        color_map=color_map,
    )
    file_handler.setFormatter(base_formatter)
    console_handler.setFormatter(color_formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.info(f"日志文件保存至: {log_file}")

    return logger


def load_config(config_path: str) -> Dict:
    """
    加载 JSON 配置文件。
    """
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    return config


def load_data(data_path: str) -> List[Dict]:
    """
    加载数据集文件。
    """
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data

def filter_missing_fields(
    data: List[Dict],
    required_keys: List[str],
    split_name: str,
    logger: logging.Logger,
) -> List[Dict]:
    """
    过滤缺少必须字段的样本并记录日志。
    """
    filtered = []
    dropped_ids = []

    for item in data:
        has_required = all(key in item for key in required_keys)
        if not has_required:
            dropped_ids.append(item.get("id"))
            continue

        new_point = item.get("new_point")
        new_options_dist = item.get("new_options_dist")
        valid_point = isinstance(new_point, dict) and len(new_point) > 0
        valid_dist = isinstance(new_options_dist, dict) and len(new_options_dist) > 0

        if valid_point and valid_dist:
            filtered.append(item)
        else:
            dropped_ids.append(item.get("id"))

    if dropped_ids:
        logger.warning(
            f"{split_name} 集过滤 {len(dropped_ids)} 条缺少 {required_keys} 的样本，示例ID: {dropped_ids[:10]}"
        )

    return filtered


def analyze_class_distribution(data: List[Dict], split_name: str, logger: logging.Logger):
    """
    分析数据集中类别数的分布情况。
    """
    from collections import Counter

    class_num_counts = Counter()

    for item in data:
        if "new_options_dist" in item:
            num_classes = len(item["new_options_dist"])
            class_num_counts[num_classes] += 1

    logger.info(f"\n{split_name}集类别数分布:")
    total = sum(class_num_counts.values())
    for num_classes in sorted(class_num_counts.keys()):
        count = class_num_counts[num_classes]
        percentage = count / total * 100
        logger.info(f"  {num_classes}类: {count}个样本 ({percentage:.2f}%)")

def normalize_distribution(probs: np.ndarray) -> np.ndarray:
    # 转成 numpy 数组
    probs = np.asarray(probs, dtype=np.float64)
    # 处理 NaN 和 Inf
    probs = np.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    # 去掉负数
    probs = np.clip(probs, a_min=0.0, a_max=None)
    # 计算总和
    total = probs.sum()
    if not np.isfinite(total) or total <= 0.0: # 异常情况处理:负数或全为0
        if probs.size == 0:
            return probs
        return np.full(probs.shape, 1.0 / probs.size, dtype=np.float64)
    return probs / total # 正常归一化

def compute_jsd_score(pred_probs: np.ndarray, gold_probs: np.ndarray) -> float:
    """计算 1-jsd 分数"""
    pred_probs = normalize_distribution(pred_probs)
    gold_probs = normalize_distribution(gold_probs)
    js_distance = distance.jensenshannon(gold_probs, pred_probs)
    if not np.isfinite(js_distance):
        return 0.0
    return float(1.0 - js_distance)


def compute_emd_score(pred_probs: np.ndarray, gold_probs: np.ndarray) -> float:
    """计算 emd 分数"""
    pred_probs = normalize_distribution(pred_probs)
    gold_probs = normalize_distribution(gold_probs)
    return float(
        wasserstein_distance(
            pred_probs , gold_probs
        )
    )