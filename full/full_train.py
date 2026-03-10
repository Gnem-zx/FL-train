# -*- coding: utf-8 -*-
"""
全参数训练脚本 - 训练DeBERTa-v3-base模型预测粗粒度选项概率分布

本脚本用于训练模型预测粗粒度分类（如"第一类"、"第二类"、"第三类"）的概率分布
训练目标是使模型输出的概率分布尽可能接近真实标注的分布

使用方法: CUDA_VISIBLE_DEVICES=3  python full_train.py --config full.json
"""

import os
import json
import argparse
import logging
import random
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModel,
    AutoConfig,
    DebertaV2Tokenizer,
    get_linear_schedule_with_warmup,
)
from scipy.spatial import distance
from scipy.stats import wasserstein_distance
from tqdm import tqdm


# ==================== 工具函数 ====================

def set_seed(seed: int):
    """
    设置随机种子以确保实验可复现
    
    Args:
        seed: 随机种子值
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logger(output_dir: str) -> logging.Logger:
    """
    设置日志记录器，同时输出到控制台和文件
    
    Args:
        output_dir: 输出目录路径
        
    Returns:
        配置好的日志记录器
    """
    class ColorFormatter(logging.Formatter):
        """为不同日志等级添加ANSI颜色"""

        def __init__(self, *args, color_map=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.color_map = color_map or {}

        def format(self, record):
            message = super().format(record)
            color = self.color_map.get(record.levelno, "")
            reset = "\033[0m"
            return f"{color}{message}{reset}" if color else message

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成带时间戳的日志文件名
    timestamp = datetime.now().strftime("%m%d%H%M")
    log_file = os.path.join(output_dir, f"training_log_{timestamp}.log")
    
    # 配置日志格式
    logger = logging.getLogger("full_train")
    logger.setLevel(logging.INFO)
    
    # 清除已有的handler
    logger.handlers.clear()
    
    # 文件handler
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    
    # 控制台handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # 设置格式与颜色
    base_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    color_map = {
        logging.DEBUG: "\033[36m",      # 青色
        logging.INFO: "\033[32m",       # 绿色
        logging.WARNING: "\033[33m",   # 黄色
        logging.ERROR: "\033[31m",     # 红色
        logging.CRITICAL: "\033[41m",  # 红底
    }
    color_formatter = ColorFormatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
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
    加载JSON配置文件
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        配置字典
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    return config


def load_data(data_path: str) -> List[Dict]:
    """
    加载数据集文件
    
    Args:
        data_path: 数据文件路径
        
    Returns:
        数据列表
    """
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def filter_missing_fields(
    data: List[Dict],
    required_keys: List[str],
    split_name: str,
    logger: logging.Logger
) -> List[Dict]:
    """
    过滤缺少必须字段的样本并记录日志
    """
    filtered = []
    dropped_ids = []

    for item in data:
        has_required = all(key in item for key in required_keys)
        if not has_required:
            dropped_ids.append(item.get('id'))
            continue

        # 防止空字典或错误类型进入训练，避免后续掩码全0导致除零/NaN
        new_point = item.get('new_point')
        new_options_dist = item.get('new_options_dist')
        valid_point = isinstance(new_point, dict) and len(new_point) > 0
        valid_dist = isinstance(new_options_dist, dict) and len(new_options_dist) > 0

        if valid_point and valid_dist:
            filtered.append(item)
        else:
            dropped_ids.append(item.get('id'))

    if dropped_ids:
        logger.warning(
            f"{split_name} 集过滤 {len(dropped_ids)} 条缺少 {required_keys} 的样本，示例ID: {dropped_ids[:10]}"
        )

    return filtered


def analyze_class_distribution(data: List[Dict], split_name: str, logger: logging.Logger):
    """
    分析数据集中类别数的分布情况
    
    Args:
        data: 数据列表
        split_name: 数据集名称（训练/验证/测试）
        logger: 日志记录器
    """
    from collections import Counter
    
    class_num_counts = Counter()
    
    for item in data:
        if 'new_options_dist' in item:
            num_classes = len(item['new_options_dist'])
            class_num_counts[num_classes] += 1
    
    logger.info(f"\n{split_name}集类别数分布:")
    total = sum(class_num_counts.values())
    for num_classes in sorted(class_num_counts.keys()):
        count = class_num_counts[num_classes]
        percentage = count / total * 100
        logger.info(f"  {num_classes}类: {count}个样本 ({percentage:.2f}%)")


# ==================== 数据处理 ====================

class CoarseGrainedDataset(Dataset):
    """
    粗粒度分类数据集
    
    用于处理包含粗粒度分类标签的数据，将文本转换为模型输入格式
    """
    
    def __init__(
        self,
        data: List[Dict],
        tokenizer,
        max_length: int = 512,
        num_classes: int = 3
    ):
        """
        初始化数据集
        
        Args:
            data: 原始数据列表
            tokenizer: 分词器
            max_length: 最大序列长度
            num_classes: 粗粒度分类数量（最大类别数）
        """
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.num_classes = num_classes
        
    def __len__(self) -> int:
        return len(self.data)
    
    def _build_input_text(self, item: Dict) -> str:
        """
        构建输入文本
        
        将instruction、input、options和粗粒度分类信息拼接成完整的输入文本
        
        Args:
            item: 单条数据
            
        Returns:
            构建好的输入文本
        """
        # 基础文本：instruction + input
        text = item['instruction'] + item['input']
        
        # 添加选项
        for opt in item['options']:
            text += opt + " "
        
        # 添加粗粒度分类信息
        def to_english_class(name: str) -> str:
            mapping = {
                "第一类": "Class 1",
                "第二类": "Class 2",
                "第三类": "Class 3",
                "第四类": "Class 4",
                "第五类": "Class 5",
            }
            return mapping.get(name, name)

        text += "\nCoarse categories: "
        new_point = item['new_point']
        for class_name, options in new_point.items():
            class_name_en = to_english_class(class_name)
            text += f"{class_name_en} includes {','.join(options)}; "
        
        return text.strip()
    
    def _get_distribution(self, item: Dict) -> np.ndarray:
        """
        获取粗粒度分布标签
        
        将new_options_dist转换为固定长度的概率分布数组
        
        Args:
            item: 单条数据
            
        Returns:
            概率分布数组（归一化后）
        """
        new_options_dist = item['new_options_dist']
        
        # 创建固定长度的分布数组
        dist = np.zeros(self.num_classes, dtype=np.float32)
        
        # 填充分布值
        class_names = list(new_options_dist.keys())
        actual_num = len(class_names)
        for i, class_name in enumerate(class_names):
            if i < self.num_classes:
                dist[i] = new_options_dist[class_name]
        
        # 只对实际存在的类别进行归一化
        if actual_num > 0:
            actual_sum = dist[:actual_num].sum()
            if actual_sum > 0:
                dist[:actual_num] = dist[:actual_num] / actual_sum
        
        return dist
    
    def __getitem__(self, idx: int) -> Dict:
        """
        获取单条数据
        
        Args:
            idx: 数据索引
            
        Returns:
            包含input_ids、attention_mask和labels的字典
        """
        item = self.data[idx]
        
        # 构建输入文本
        text = self._build_input_text(item)
        
        # 分词
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # 获取分布标签
        labels = self._get_distribution(item)
        
        # 获取实际类别数
        actual_num_classes = len(item['new_options_dist'])
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(labels, dtype=torch.float32),
            'actual_num_classes': actual_num_classes,
            'raw_item': item  # 保留原始数据用于日志打印
        }


def collate_fn(batch: List[Dict]) -> Dict:
    """
    批次数据整理函数
    
    Args:
        batch: 批次数据列表
        
    Returns:
        整理后的批次数据字典
    """
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    labels = torch.stack([item['labels'] for item in batch])
    actual_num_classes = [item['actual_num_classes'] for item in batch]
    raw_items = [item['raw_item'] for item in batch]
    
    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels,
        'actual_num_classes': actual_num_classes,
        'raw_items': raw_items
    }


# ==================== 模型定义 ====================

class DistributionPredictionModel(nn.Module):
    """
    概率分布预测模型
    
    基于DeBERTa的概率分布预测模型，输出粗粒度分类的概率分布
    """
    
    def __init__(self, model_name: str, num_classes: int = 3, dropout: float = 0.1):
        """
        初始化模型
        
        Args:
            model_name: 预训练模型名称或路径
            num_classes: 输出类别数
            dropout: Dropout比率
        """
        super().__init__()
        
        # 加载预训练模型
        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        
        hidden_size = self.config.hidden_size
        
        # 分类头：将编码器输出映射到概率分布
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes)
        )
        
        self.num_classes = num_classes
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            input_ids: 输入token ID
            attention_mask: 注意力掩码
            
        Returns:
            概率分布 (batch_size, num_classes)
        """
        # 获取编码器输出
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # 使用[CLS] token的表示
        cls_output = outputs.last_hidden_state[:, 0, :]
        
        # 通过分类头得到logits
        logits = self.classifier(cls_output)
        
        # 使用softmax转换为概率分布
        probs = F.softmax(logits, dim=-1)
        
        return probs


# ==================== 损失函数 ====================

class DistributionLoss(nn.Module):
    """
    分布损失函数
    
    支持多种损失函数类型：
    1. 'kl_mse': KL散度 + MSE (默认)
    2. 'jsd': Jensen-Shannon Divergence
    3. 'cross_entropy': Soft Cross Entropy
    """
    
    def __init__(self, loss_type: str = 'kl_mse', kl_weight: float = 1.0, mse_weight: float = 0.5):
        """
        初始化损失函数
        
        Args:
            loss_type: 损失函数类型 ('kl_mse', 'jsd', 'cross_entropy')
            kl_weight: KL散度损失权重 (用于 kl_mse)
            mse_weight: MSE损失权重 (用于 kl_mse)
        """
        super().__init__()
        self.loss_type = loss_type
        self.kl_weight = kl_weight
        self.mse_weight = mse_weight
        
    def forward(
        self,
        pred_probs: torch.Tensor,
        target_probs: torch.Tensor,
        actual_num_classes: List[int]
    ) -> torch.Tensor:
        """
        计算损失（带类别掩码）
        
        Args:
            pred_probs: 预测概率分布 (batch_size, num_classes)
            target_probs: 目标概率分布 (batch_size, num_classes)
            actual_num_classes: 每个样本实际的类别数
            
        Returns:
            总损失值
        """
        batch_size = pred_probs.size(0)
        
        # 创建掩码：只对实际存在的类别计算损失
        mask = torch.zeros_like(pred_probs)
        for i, num_classes in enumerate(actual_num_classes):
            mask[i, :num_classes] = 1.0
        
        # 避免数值问题
        pred_probs = pred_probs.clamp(min=1e-8)
        target_probs = target_probs.clamp(min=1e-8)
        
        # 对每个样本，根据实际类别数重新归一化预测概率
        masked_pred = pred_probs * mask
        masked_pred_sum = masked_pred.sum(dim=1, keepdim=True).clamp(min=1e-8)
        normalized_pred = masked_pred / masked_pred_sum
        
        # 根据配置选择损失函数
        if self.loss_type == 'jsd':
            return self._compute_jsd_loss(normalized_pred, target_probs, mask)
        elif self.loss_type == 'cross_entropy':
             return self._compute_cross_entropy(normalized_pred, target_probs, mask)
        else: # default to kl_mse
            return self._compute_kl_mse_loss(normalized_pred, target_probs, mask, batch_size)

    def _compute_kl_mse_loss(self, pred_probs, target_probs, mask, batch_size):
        # KL散度: sum(target * log(target / pred))
        # 逐样本计算，只考虑有效类别
        # 注意：pred_probs 在无效类别位上可能为0，直接log会得到-inf，随后与0掩码相乘会产生 NaN。
        # 先clamp保证log项有限，再乘mask。
        pred_safe = pred_probs.clamp(min=1e-12)
        target_safe = target_probs.clamp(min=1e-12)

        kl_element = target_safe * (target_safe.log() - pred_safe.log())
        kl_loss = (kl_element * mask).sum() / batch_size
        
        # 计算MSE损失（只在有效类别上）
        valid_count = mask.sum().clamp(min=1.0)
        mse_loss = ((pred_probs - target_probs) ** 2 * mask).sum() / valid_count
        
        return self.kl_weight * kl_loss + self.mse_weight * mse_loss

    def _compute_jsd_loss(self, pred_probs, target_probs, mask):
        """计算 Jensen-Shannon Divergence Loss"""
        # M = 0.5 * (P + Q)
        m_probs = 0.5 * (pred_probs + target_probs)
        # Clamp M to avoid log(0)
        m_probs = m_probs.clamp(min=1e-12)
        log_m = m_probs.log()
        
        # JSD = 0.5 * KL(P||M) + 0.5 * KL(Q||M)
        # KL(P||M) = sum( P * (logP - logM) )
        
        # Helper to compute KL(P||Q) safely where P might be 0
        def safe_kl(p, log_p, log_q):
            # p * (log_p - log_q)
            # If p=0, term should be 0.
            # We assume p is already clamped or we deal with 0 * inf.
            # Using PyTorch, 0 * inf is nan.
            # So we only compute where mask > 0
            
            # Since we cannot easily index with mask in a vectorized way without flattening, 
            # we can clamp p for the log calculation, and separate the multiplication.
            # But p is already masked (has exact 0s).
            
            # Safe log P: clamp to epsilon
            p_safe = p.clamp(min=1e-12)
            log_p_safe = p_safe.log()
            
            # Term: p * (log_p_safe - log_q)
            # If p=0: 0 * (log(eps) - log_q) = 0 * finite = 0. Correct.
            return p * (log_p_safe - log_q)

        # KL(P||M)
        kl_p_m_element = safe_kl(pred_probs, None, log_m) * mask
        
        # KL(Q||M)
        kl_q_m_element = safe_kl(target_probs, None, log_m) * mask
        
        # Sum over classes
        jsd_val = 0.5 * (kl_p_m_element.sum(dim=1) + kl_q_m_element.sum(dim=1))
        
        return jsd_val.mean()

    def _compute_cross_entropy(self, pred_probs, target_probs, mask):
        # Soft Cross Entropy: -sum(target * log(pred))
        # Handle log(0) in pred by clamping
        log_pred = pred_probs.clamp(min=1e-12).log()
        return -(target_probs * log_pred * mask).sum() / pred_probs.size(0)


# ==================== 评估函数 ====================

def compute_metrics(
    predictions: List[np.ndarray],
    labels: List[np.ndarray],
    actual_num_classes_list: List[int]
) -> Dict[str, float]:
    """
    计算评估指标
    
    Args:
        predictions: 预测概率分布列表
        labels: 真实概率分布列表
        actual_num_classes_list: 实际类别数列表
        
    Returns:
        包含各项指标的字典
    """
    from collections import defaultdict
    
    jsd_scores = []
    emd_scores = []
    eps = 1e-12  # 防止除0或log(0)
    
    # 按类别数分组统计
    jsd_by_num_classes = defaultdict(list)
    
    for pred, label, num_classes in zip(predictions, labels, actual_num_classes_list):
        # 只取实际类别数的部分，并裁剪到非负
        pred_probs = np.clip(np.asarray(pred[:num_classes], dtype=np.float64), 0.0, None)
        gold_probs = np.clip(np.asarray(label[:num_classes], dtype=np.float64), 0.0, None)

        pred_sum = pred_probs.sum()
        gold_sum = gold_probs.sum()

        # 若概率和为0，跳过该样本以避免nan
        if pred_sum <= 0 or gold_sum <= 0:
            continue

        pred_probs = pred_probs / max(pred_sum, eps)
        gold_probs = gold_probs / max(gold_sum, eps)

        # 计算JSD (Jensen-Shannon Divergence)
        jsd = 1.0 - distance.jensenshannon(gold_probs, pred_probs)
        # 过滤nan/inf
        if not np.isfinite(jsd):
            continue
        jsd_scores.append(jsd)
        jsd_by_num_classes[num_classes].append(jsd)
        
        # 计算EMD (Earth Mover's Distance / Wasserstein Distance)
        emd = wasserstein_distance(gold_probs, pred_probs)
        if np.isfinite(emd):
            emd_scores.append(emd)
    
    metrics = {
        'jsd': float(np.mean(jsd_scores)) if jsd_scores else 0.0,
        'emd': float(np.mean(emd_scores)) if emd_scores else 0.0,
        'jsd_std': float(np.std(jsd_scores)) if jsd_scores else 0.0,
        'emd_std': float(np.std(emd_scores)) if emd_scores else 0.0
    }
    
    # 添加按类别数的JSD统计
    for num_classes in sorted(jsd_by_num_classes.keys()):
        scores = jsd_by_num_classes[num_classes]
        metrics[f'jsd_{num_classes}class'] = float(np.mean(scores)) if scores else 0.0
    
    return metrics


# ==================== 训练和评估函数 ====================

def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    criterion: nn.Module,
    device: torch.device,
    logger: logging.Logger,
    logging_steps: int,
    max_grad_norm: float
) -> float:
    """
    训练一个epoch
    
    Args:
        model: 模型
        dataloader: 数据加载器
        optimizer: 优化器
        scheduler: 学习率调度器
        criterion: 损失函数
        device: 设备
        logger: 日志记录器
        logging_steps: 日志打印步数
        max_grad_norm: 梯度裁剪阈值
        
    Returns:
        平均训练损失
    """
    model.train()
    total_loss = 0.0
    num_steps = 0
    
    progress_bar = tqdm(dataloader, desc="Training", leave=False)
    
    for step, batch in enumerate(progress_bar):
        # 将数据移到设备
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        actual_num_classes = batch['actual_num_classes']
        
        # 前向传播
        pred_probs = model(input_ids, attention_mask)
        
        # 计算损失
        loss = criterion(pred_probs, labels, actual_num_classes)
        
        # 反向传播
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        
        # 更新参数
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        
        total_loss += loss.item()
        num_steps += 1
        
        # 更新进度条
        progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # 定期打印日志
        if (step + 1) % logging_steps == 0:
            avg_loss = total_loss / num_steps
            logger.info(f"Step {step + 1}, Average Loss: {avg_loss:.4f}, LR: {scheduler.get_last_lr()[0]:.2e}")
    
    return total_loss / num_steps


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    logger: logging.Logger,
    print_examples: int = 0
) -> Tuple[float, Dict[str, float], List[Dict]]:
    """
    评估模型
    
    Args:
        model: 模型
        dataloader: 数据加载器
        criterion: 损失函数
        device: 设备
        logger: 日志记录器
        print_examples: 打印示例数量
        
    Returns:
        平均损失、评估指标字典、预测示例列表
    """
    model.eval()
    total_loss = 0.0
    num_steps = 0
    
    all_predictions = []
    all_labels = []
    all_actual_num_classes = []
    examples = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            actual_num_classes = batch['actual_num_classes']
            raw_items = batch['raw_items']
            
            # 前向传播
            pred_probs = model(input_ids, attention_mask)
            
            # 计算损失
            loss = criterion(pred_probs, labels, actual_num_classes)
            total_loss += loss.item()
            num_steps += 1
            
            # 收集预测结果
            pred_probs_np = pred_probs.cpu().numpy()
            labels_np = labels.cpu().numpy()
            
            for i in range(len(pred_probs_np)):
                all_predictions.append(pred_probs_np[i])
                all_labels.append(labels_np[i])
                all_actual_num_classes.append(actual_num_classes[i])
                
                # 收集示例
                if len(examples) < print_examples:
                    examples.append({
                        'raw_item': raw_items[i],
                        'prediction': pred_probs_np[i],
                        'label': labels_np[i],
                        'actual_num_classes': actual_num_classes[i]
                    })
    
    # 计算评估指标
    metrics = compute_metrics(all_predictions, all_labels, all_actual_num_classes)
    
    return total_loss / num_steps, metrics, examples


def print_training_examples(dataloader: DataLoader, tokenizer, num_examples: int, logger: logging.Logger):
    """
    打印训练数据示例
    
    Args:
        dataloader: 数据加载器
        tokenizer: 分词器
        num_examples: 打印数量
        logger: 日志记录器
    """
    logger.info("=" * 50)
    logger.info("训练数据示例:")
    logger.info("=" * 50)
    
    count = 0
    for batch in dataloader:
        raw_items = batch['raw_items']
        input_ids = batch['input_ids']
        labels = batch['labels']
        
        for i in range(len(raw_items)):
            if count >= num_examples:
                return
            
            item = raw_items[i]
            input_text = tokenizer.decode(input_ids[i], skip_special_tokens=True)
            label = labels[i].numpy()
            
            logger.info(f"\n--- 示例 {count + 1} ---")
            logger.info(f"ID: {item['id']}")
            logger.info(f"输入文本 :\n{input_text}")
            logger.info(f"粗粒度分类: {item['new_point']}")
            logger.info(f"目标分布: {dict(item['new_options_dist'])}")
            logger.info(f"归一化后标签: {label}")
            
            count += 1


def print_prediction_examples(examples: List[Dict], logger: logging.Logger):
    """
    打印预测结果示例
    
    Args:
        examples: 预测示例列表
        logger: 日志记录器
    """
    logger.info("=" * 50)
    logger.info("预测结果示例:")
    logger.info("=" * 50)
    
    for i, example in enumerate(examples):
        item = example['raw_item']
        pred = example['prediction']
        label = example['label']
        num_classes = example['actual_num_classes']
        
        # 获取类别名称
        class_names = list(item['new_options_dist'].keys())
        
        logger.info(f"\n--- 示例 {i + 1} ---")
        logger.info(f"ID: {item['id']}")
        logger.info(f"输入文本: {item['instruction'] + item['input'] + ' '.join(item['options'])}")
        logger.info(f"粗粒度分类: {item['new_point']}")
        
        # 针对实际类别重新归一化，便于阅读
        eps = 1e-12
        pred_valid = np.clip(pred[:num_classes], 0.0, None)
        label_valid = np.clip(label[:num_classes], 0.0, None)
        pred_norm = pred_valid / max(pred_valid.sum(), eps)
        label_norm = label_valid / max(label_valid.sum(), eps)

        # 打印真实分布和预测分布
        logger.info("真实分布 vs 预测分布:")
        for j in range(num_classes):
            class_name = class_names[j] if j < len(class_names) else f"类别{j+1}"
            logger.info(f"  {class_name}: 真实={label_norm[j]:.4f}, 预测={pred_norm[j]:.4f}")
        
        # 计算该样本的JSD
        jsd = 1.0 - distance.jensenshannon(label_norm, pred_norm)
        logger.info(f"JSD得分: {jsd:.4f}")


# ==================== 主函数 ====================

def main():
    """
    主函数 - 执行完整的训练流程
    """
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="全参数训练DeBERTa模型预测粗粒度概率分布")
    parser.add_argument('--config',  default="full.json", type=str, required=False, help='配置文件路径')
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 设置输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(config['output_dir'], f"full_train_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置日志
    logger = setup_logger(output_dir)
    logger.info("开始全参数训练")
    logger.info(f"配置文件: {args.config}")
    logger.info(f"配置内容: {json.dumps(config, indent=2, ensure_ascii=False)}")
    
    # 保存配置到输出目录
    config_save_path = os.path.join(output_dir, "config.json")
    with open(config_save_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    logger.info(f"配置已保存至: {config_save_path}")
    
    # 设置随机种子
    set_seed(config['seed'])
    logger.info(f"随机种子: {config['seed']}")
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    
    # ==================== 加载数据 ====================
    logger.info("加载数据集...")
    
    train_data = load_data(config['train_data_path'])
    valid_data = load_data(config['valid_data_path'])
    test_data = load_data(config['test_data_path'])

    logger.info(f"训练集大小: {len(train_data)}")
    logger.info(f"验证集大小: {len(valid_data)}")
    logger.info(f"测试集大小: {len(test_data)}")

    required_keys = ['new_point', 'new_options_dist']
    train_data = filter_missing_fields(train_data, required_keys, "训练", logger)
    valid_data = filter_missing_fields(valid_data, required_keys, "验证", logger)
    test_data = filter_missing_fields(test_data, required_keys, "测试", logger)

    logger.info(f"过滤后训练集大小: {len(train_data)}")
    logger.info(f"过滤后验证集大小: {len(valid_data)}")
    logger.info(f"过滤后测试集大小: {len(test_data)}")
        # 分析类别数分布
    analyze_class_distribution(train_data, "训练", logger)
    analyze_class_distribution(valid_data, "验证", logger)
    analyze_class_distribution(test_data, "测试", logger)
        # ==================== 加载分词器和模型 ====================
    logger.info(f"加载分词器: {config['model_name']}")
    # Deberta V3 uses DebertaV2Tokenizer (based on SentencePiece)
    # Explicitly use DebertaV2Tokenizer to avoid conversion errors with AutoTokenizer
    tokenizer = DebertaV2Tokenizer.from_pretrained(
        config['model_name'], use_fast=False, fix_mistral_regex=True
    )
    
    logger.info(f"加载模型: {config['model_name']}")
    model = DistributionPredictionModel(
        model_name=config['model_name'],
        num_classes=config['num_classes']
    )
    model.to(device)
    
    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"模型总参数量: {total_params:,}")
    logger.info(f"可训练参数量: {trainable_params:,}")
    
    # ==================== 创建数据集和数据加载器 ====================
    logger.info("创建数据集...")
    
    train_dataset = CoarseGrainedDataset(
        train_data, tokenizer, config['max_length'], config['num_classes']
    )
    valid_dataset = CoarseGrainedDataset(
        valid_data, tokenizer, config['max_length'], config['num_classes']
    )
    test_dataset = CoarseGrainedDataset(
        test_data, tokenizer, config['max_length'], config['num_classes']
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['dataloader_num_workers'],
        collate_fn=collate_fn,
        pin_memory=True
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['dataloader_num_workers'],
        collate_fn=collate_fn,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['dataloader_num_workers'],
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    # ==================== 打印训练数据示例 ====================
    print_training_examples(
        train_loader, tokenizer, config['print_train_examples'], logger
    )
    
    # ==================== 设置优化器和学习率调度器 ====================
    logger.info("设置优化器和学习率调度器...")
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    total_steps = len(train_loader) * config['num_epochs']
    warmup_steps = int(total_steps * config['warmup_ratio'])
    
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    logger.info(f"总训练步数: {total_steps}")
    logger.info(f"预热步数: {warmup_steps}")
    
    # ==================== 设置损失函数 ====================
    criterion = DistributionLoss(
        loss_type=config.get('loss_type', 'kl_mse')
    )
    
    # ==================== 训练循环 ====================
    logger.info("开始训练...")
    
    best_jsd = 0.0
    best_epoch = 0
    
    for epoch in range(config['num_epochs']):
        logger.info(f"\n{'='*50}")
        logger.info(f"Epoch {epoch + 1}/{config['num_epochs']}")
        logger.info(f"{'='*50}")
        
        # 训练
        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler, criterion,
            device, logger, config['logging_steps'], config['max_grad_norm']
        )
        logger.info(f"训练损失: {train_loss:.4f}")
        
        # 验证
        valid_loss, valid_metrics, _ = evaluate(
            model, valid_loader, criterion, device, logger
        )
        logger.info(f"验证损失: {valid_loss:.4f}")
        logger.info(f"验证JSD: {valid_metrics['jsd']:.4f} (±{valid_metrics['jsd_std']:.4f})")
        logger.info(f"验证EMD: {valid_metrics['emd']:.4f} (±{valid_metrics['emd_std']:.4f})")
        
        # 打印按类别数的详细指标
        for key in sorted(valid_metrics.keys()):
            if key.startswith('jsd_') and key.endswith('class'):
                logger.info(f"  {key}: {valid_metrics[key]:.4f}")
        
        # 保存最佳模型
        if valid_metrics['jsd'] > best_jsd:
            best_jsd = valid_metrics['jsd']
            best_epoch = epoch + 1
            
            best_model_path = os.path.join(output_dir, "best_model")
            os.makedirs(best_model_path, exist_ok=True)
            
            # 保存模型
            torch.save(model.state_dict(), os.path.join(best_model_path, "pytorch_model.bin"))
            model.config.save_pretrained(best_model_path)
            tokenizer.save_pretrained(best_model_path)
            
            logger.info(f"保存最佳模型到: {best_model_path}")
            logger.info(f"最佳JSD: {best_jsd:.4f} (Epoch {best_epoch})")
        
        # 定期保存检查点
        if (epoch + 1) % config.get('save_steps', 1) == 0:
            checkpoint_path = os.path.join(output_dir, f"checkpoint-epoch-{epoch + 1}")
            os.makedirs(checkpoint_path, exist_ok=True)
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_jsd': best_jsd,
            }, os.path.join(checkpoint_path, "checkpoint.pt"))
            logger.info(f"保存检查点到: {checkpoint_path}")
    
    # ==================== 测试评估 ====================
    logger.info("\n" + "=" * 50)
    logger.info("在测试集上评估...")
    logger.info("=" * 50)
    
    # 加载最佳模型
    best_model_path = os.path.join(output_dir, "best_model", "pytorch_model.bin")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    logger.info(f"加载最佳模型: {best_model_path}")
    
    # 测试评估
    test_loss, test_metrics, test_examples = evaluate(
        model, test_loader, criterion, device, logger,
        print_examples=config['print_predict_examples']
    )
    
    logger.info(f"测试损失: {test_loss:.4f}")
    logger.info(f"测试JSD: {test_metrics['jsd']:.4f} (±{test_metrics['jsd_std']:.4f})")
    logger.info(f"测试EMD: {test_metrics['emd']:.4f} (±{test_metrics['emd_std']:.4f})")
        # 打印按类别数的详细指标
    logger.info("\n按类别数的JSD得分:")
    for key in sorted(test_metrics.keys()):
        if key.startswith('jsd_') and key.endswith('class'):
            logger.info(f"  {key}: {test_metrics[key]:.4f}")
        # ==================== 打印预测结果示例 ====================
    print_prediction_examples(test_examples, logger)
    
    # ==================== 保存最终结果 ====================
    results = {
        'best_epoch': best_epoch,
        'best_valid_jsd': float(best_jsd),
        'test_metrics': {k: float(v) for k, v in test_metrics.items()},
        'config': config
    }
    
    results_path = os.path.join(output_dir, "results.json")
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    logger.info(f"\n训练完成！")
    logger.info(f"最佳验证JSD: {best_jsd:.4f} (Epoch {best_epoch})")
    logger.info(f"测试JSD: {test_metrics['jsd']:.4f}")
    logger.info(f"结果已保存至: {results_path}")
    logger.info(f"模型已保存至: {os.path.join(output_dir, 'best_model')}")


if __name__ == "__main__":
    # 设置环境变量 CUDA_VISIBLE_DEVICES=3
    # os.environ["CUDA_VISIBLE_DEVICES"] = "5"
    main()
    # python full_train.py --config full.json
