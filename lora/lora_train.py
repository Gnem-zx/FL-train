# -*- coding: utf-8 -*-
"""
LoRA微调训练脚本 - 在全参训练后的模型基础上进行细粒度选项概率分布预测

本脚本用于在全参训练后的模型上应用LoRA微调，
训练目标是使模型能够准确预测细粒度选项（如A、B、C、D等）的概率分布

使用方法: python lora_train.py --config lora.json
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
    AutoTokenizer,
    AutoModel,
    AutoConfig,
    DebertaV2Tokenizer,
    get_linear_schedule_with_warmup,
)

from peft import PeftModel, get_peft_model, LoraConfig, TaskType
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
    log_file = os.path.join(output_dir, f"lora_training_log_{timestamp}.log")
    
    # 配置日志格式
    logger = logging.getLogger("lora_train")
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
        if all(key in item for key in required_keys):
            filtered.append(item)
        else:
            dropped_ids.append(item.get('id'))

    if dropped_ids:
        logger.warning(
            f"{split_name} 集过滤 {len(dropped_ids)} 条缺少 {required_keys} 的样本，示例ID: {dropped_ids[:10]}"
        )

    return filtered


def analyze_options_distribution(data: List[Dict], split_name: str, logger: logging.Logger):
    """
    分析数据集中选项数的分布情况
    
    Args:
        data: 数据列表
        split_name: 数据集名称（训练/验证/测试）
        logger: 日志记录器
    """
    from collections import Counter
    
    options_num_counts = Counter()
    
    for item in data:
        if 'options' in item:
            num_options = len(item['options'])
            options_num_counts[num_options] += 1
    
    logger.info(f"\n{split_name}集选项数分布:")
    total = sum(options_num_counts.values())
    for num_options in sorted(options_num_counts.keys()):
        count = options_num_counts[num_options]
        percentage = count / total * 100
        logger.info(f"  {num_options}个选项: {count}个样本 ({percentage:.2f}%)")


def load_encoder_from_full_checkpoint(model: nn.Module, checkpoint_dir: str, logger: logging.Logger):
    """
    从全参训练的checkpoint加载编码器权重。

    说明：full_train保存的是包含前缀"encoder."的state_dict，直接用AutoModel无法匹配，
    所以这里剥掉前缀后加载到encoder，并忽略分类头。
    """
    weight_path = os.path.join(checkpoint_dir, "pytorch_model.bin")
    if not os.path.exists(weight_path):
        logger.warning(f"未找到pytorch_model.bin: {weight_path}，跳过加载全参权重")
        return

    state = torch.load(weight_path, map_location="cpu")
    encoder_state = {k.replace("encoder.", ""): v for k, v in state.items() if k.startswith("encoder.")}
    if not encoder_state:
        logger.warning("checkpoint中未找到encoder.*权重，跳过加载；请确认full_train保存的模型文件")
        return
    missing, unexpected = model.encoder.load_state_dict(encoder_state, strict=False)
    logger.info(f"加载全参encoder权重完成，missing={len(missing)}, unexpected={len(unexpected)}")


# ==================== 数据处理 ====================

class FineGrainedDataset(Dataset):
    """
    细粒度分类数据集
    
    用于处理包含细粒度选项标签的数据，将文本转换为模型输入格式
    """
    
    def __init__(
        self,
        data: List[Dict],
        tokenizer,
        max_length: int = 512,
        max_num_options: int = 10
    ):
        """
        初始化数据集
        
        Args:
            data: 原始数据列表
            tokenizer: 分词器
            max_length: 最大序列长度
            max_num_options: 最大选项数量
        """
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_num_options = max_num_options
        
        # 选项字母到索引的映射
        self.option_to_idx = {chr(ord('A') + i): i for i in range(26)}
        
    def __len__(self) -> int:
        return len(self.data)
    
    def _build_input_text(self, item: Dict) -> str:
        """
        构建输入文本
        
        将instruction、input和options拼接成完整的输入文本
        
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
        
        return text.strip()
    
    def _get_distribution(self, item: Dict) -> Tuple[np.ndarray, int]:
        """
        获取细粒度分布标签
        
        将options_dist转换为固定长度的概率分布数组
        
        Args:
            item: 单条数据
            
        Returns:
            概率分布数组（归一化后）和实际选项数量
        """
        options_dist = item['options_dist']
        num_options = len(item['options'])
        
        # 创建固定长度的分布数组
        dist = np.zeros(self.max_num_options, dtype=np.float32)
        
        # 填充分布值
        for opt_letter, prob in options_dist.items():
            idx = self.option_to_idx.get(opt_letter, -1)
            if 0 <= idx < self.max_num_options:
                dist[idx] = prob
        
        # 归一化为概率分布
        if dist.sum() > 0:
            dist = dist / dist.sum()
        
        return dist, num_options
    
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
        labels, num_options = self._get_distribution(item)
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(labels, dtype=torch.float32),
            'num_options': num_options,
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
    num_options = [item['num_options'] for item in batch]
    raw_items = [item['raw_item'] for item in batch]
    
    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels,
        'num_options': num_options,
        'raw_items': raw_items
    }


# ==================== 模型定义 ====================

class FineGrainedDistributionModel(nn.Module):
    """
    细粒度概率分布预测模型
    
    基于DeBERTa + LoRA的细粒度选项概率分布预测模型
    """
    
    def __init__(
        self,
        model_name_or_path: str,
        max_num_options: int = 10,
        dropout: float = 0.1,
        load_pretrained: bool = True,
        temperature: float = 1.0
    ):
        """
        初始化模型
        
        Args:
            model_name_or_path: 预训练模型名称或路径（全参训练后的模型）
            max_num_options: 最大选项数量
            dropout: Dropout比率
        """
        super().__init__()
        
        # 加载配置
        self.config = AutoConfig.from_pretrained(model_name_or_path)
        
        # 加载编码器：可选择只用配置初始化，再手动加载权重，避免命名不匹配的警告
        if load_pretrained:
            self.encoder = AutoModel.from_pretrained(model_name_or_path)
        else:
            self.encoder = AutoModel.from_config(self.config)
        
        hidden_size = self.config.hidden_size
        
        # 细粒度分类头：将编码器输出映射到选项概率分布
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, max_num_options)
        )
        
        self.max_num_options = max_num_options
        self.temperature = max(temperature, 1e-6)
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        num_options: List[int] = None
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            input_ids: 输入token ID
            attention_mask: 注意力掩码
            num_options: 每个样本的实际选项数量（用于掩码）
            
        Returns:
            概率分布 (batch_size, max_num_options)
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
        
        # 如果提供了实际选项数量，则对超出范围的位置进行掩码
        if num_options is not None:
            batch_size = logits.size(0)
            mask = torch.zeros_like(logits)
            for i, n in enumerate(num_options):
                mask[i, :n] = 1.0
            # 将不需要的位置设置为极大的负数
            logits = logits.masked_fill(mask == 0, float('-inf'))
        
        # 温度缩放后再softmax，温度越小分布越尖锐
        logits = logits / self.temperature
        probs = F.softmax(logits, dim=-1)
        
        # 处理全为-inf的情况（替换为均匀分布）
        probs = torch.nan_to_num(probs, nan=0.0)
        
        return probs


def apply_lora(model: FineGrainedDistributionModel, config: Dict, logger: logging.Logger):
    """
    应用LoRA到模型
    
    Args:
        model: 原始模型
        config: 配置字典
        logger: 日志记录器
        
    Returns:
        应用了LoRA的模型
    """
    # 配置LoRA
    lora_config = LoraConfig(
        r=config['lora_r'],
        lora_alpha=config['lora_alpha'],
        lora_dropout=config['lora_dropout'],
        target_modules=config['lora_target_modules'],
        bias="none",
        task_type=TaskType.FEATURE_EXTRACTION,
    )
    
    logger.info(f"LoRA配置:")
    logger.info(f"  r: {config['lora_r']}")
    logger.info(f"  alpha: {config['lora_alpha']}")
    logger.info(f"  dropout: {config['lora_dropout']}")
    logger.info(f"  target_modules: {config['lora_target_modules']}")
    
    # 应用LoRA到编码器
    model.encoder = get_peft_model(model.encoder, lora_config)
    
    # 打印可训练参数信息
    model.encoder.print_trainable_parameters()
    
    return model


# ==================== 损失函数 ====================

class FineGrainedDistributionLoss(nn.Module):
    """
    细粒度分布损失函数
    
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
            kl_weight: KL散度损失权重
            mse_weight: MSE损失权重
        """
        super().__init__()
        self.loss_type = loss_type
        self.kl_weight = kl_weight
        self.mse_weight = mse_weight
        
    def forward(
        self,
        pred_probs: torch.Tensor,
        target_probs: torch.Tensor,
        num_options: List[int]
    ) -> torch.Tensor:
        """
        计算损失
        
        Args:
            pred_probs: 预测概率分布
            target_probs: 目标概率分布
            num_options: 每个样本实际的选项数
            
        Returns:
            总损失值
        """
        # 创建掩码：只对实际存在的选项计算损失
        mask = torch.zeros_like(pred_probs)
        for i, n in enumerate(num_options):
            mask[i, :n] = 1.0
            
        # 避免数值问题
        pred_probs = pred_probs.clamp(min=1e-12)
        target_probs = target_probs.clamp(min=1e-12)
        
        # 对每个样本，根据实际选项数重新归一化预测概率
        masked_pred = pred_probs * mask
        masked_pred_sum = masked_pred.sum(dim=1, keepdim=True).clamp(min=1e-12)
        normalized_pred = masked_pred / masked_pred_sum

        # 根据配置选择损失函数
        if self.loss_type == 'jsd':
            return self._compute_jsd_loss(normalized_pred, target_probs, mask)
        elif self.loss_type == 'cross_entropy':
             return self._compute_cross_entropy(normalized_pred, target_probs, mask)
        else: # default to kl_mse
            return self._compute_kl_mse_loss(normalized_pred, target_probs, mask)

    def _compute_kl_mse_loss(self, pred_probs, target_probs, mask):
        batch_size = pred_probs.size(0)
        
        # KL散度: sum(target * log(target / pred))
        # 逐样本计算，只考虑有效类别
        kl_element = target_probs * (target_probs.log() - pred_probs.log()) * mask
        kl_loss = kl_element.sum() / batch_size
        
        # 计算MSE损失（只在有效类别上）
        mse_loss = ((pred_probs - target_probs) ** 2 * mask).sum() / mask.sum()
        
        return self.kl_weight * kl_loss + self.mse_weight * mse_loss

    def _compute_jsd_loss(self, pred_probs, target_probs, mask):
        """计算 Jensen-Shannon Divergence Loss"""
        # M = 0.5 * (P + Q)
        m_probs = 0.5 * (pred_probs + target_probs)
        m_probs = m_probs.clamp(min=1e-12)
        
        log_m = m_probs.log()
        
        def safe_kl(p, log_p, log_q):
             p_safe = p.clamp(min=1e-12)
             log_p_safe = p_safe.log()
             return p * (log_p_safe - log_q)

        # KL(P||M)
        kl_p_m_element = safe_kl(pred_probs, None, log_m) * mask
        
        # KL(Q||M)
        kl_q_m_element = safe_kl(target_probs, None, log_m) * mask
        
        # Sum over classes, mean over batch
        jsd_val = 0.5 * (kl_p_m_element.sum(dim=1) + kl_q_m_element.sum(dim=1))
        
        return jsd_val.mean()

    def _compute_cross_entropy(self, pred_probs, target_probs, mask):
        # Soft Cross Entropy: -sum(target * log(pred))
        log_pred = pred_probs.clamp(min=1e-12).log()
        return -(target_probs * log_pred * mask).sum() / pred_probs.size(0)


# ==================== 评估函数 ====================

def compute_metrics(
    predictions: List[np.ndarray],
    labels: List[np.ndarray],
    num_options_list: List[int]
) -> Dict[str, float]:
    """
    计算评估指标
    
    Args:
        predictions: 预测概率分布列表
        labels: 真实概率分布列表
        num_options_list: 实际选项数列表
        
    Returns:
        包含各项指标的字典
    """
    from collections import defaultdict
    
    jsd_scores = []
    emd_scores = []
    
    # 按选项数分组统计
    jsd_by_num_options = defaultdict(list)
    
    for pred, label, num_options in zip(predictions, labels, num_options_list):
        # 只取实际选项数的部分
        pred_probs = pred[:num_options]
        gold_probs = label[:num_options]
        
        # 重新归一化
        if pred_probs.sum() > 0:
            pred_probs = pred_probs / pred_probs.sum()
        if gold_probs.sum() > 0:
            gold_probs = gold_probs / gold_probs.sum()
        
        # 计算JSD (Jensen-Shannon Divergence)
        jsd = 1.0 - distance.jensenshannon(gold_probs, pred_probs)
        jsd_scores.append(jsd)
        jsd_by_num_options[num_options].append(jsd)
        
        # 计算EMD (Earth Mover's Distance / Wasserstein Distance)
        emd = wasserstein_distance(gold_probs, pred_probs)
        emd_scores.append(emd)
    
    metrics = {
        'jsd': float(np.mean(jsd_scores)),
        'emd': float(np.mean(emd_scores)),
        'jsd_std': float(np.std(jsd_scores)),
        'emd_std': float(np.std(emd_scores))
    }
    
    # 添加按选项数的JSD统计
    for num_options in sorted(jsd_by_num_options.keys()):
        scores = jsd_by_num_options[num_options]
        metrics[f'jsd_{num_options}opts'] = float(np.mean(scores))
    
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
        num_options = batch['num_options']
        
        # 前向传播
        pred_probs = model(input_ids, attention_mask, num_options)
        
        # 计算损失
        loss = criterion(pred_probs, labels, num_options)
        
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
    all_num_options = []
    examples = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            num_options = batch['num_options']
            raw_items = batch['raw_items']
            
            # 前向传播
            pred_probs = model(input_ids, attention_mask, num_options)
            
            # 计算损失
            loss = criterion(pred_probs, labels, num_options)
            total_loss += loss.item()
            num_steps += 1
            
            # 收集预测结果
            pred_probs_np = pred_probs.cpu().numpy()
            labels_np = labels.cpu().numpy()
            
            for i in range(len(pred_probs_np)):
                all_predictions.append(pred_probs_np[i])
                all_labels.append(labels_np[i])
                all_num_options.append(num_options[i])
                
                # 收集示例
                if len(examples) < print_examples:
                    examples.append({
                        'raw_item': raw_items[i],
                        'prediction': pred_probs_np[i],
                        'label': labels_np[i],
                        'num_options': num_options[i]
                    })
    
    # 计算评估指标
    metrics = compute_metrics(all_predictions, all_labels, all_num_options)
    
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
    logger.info("训练数据示例 (细粒度选项预测):")
    logger.info("=" * 50)
    
    # 选项索引到字母的映射
    idx_to_option = {i: chr(ord('A') + i) for i in range(26)}
    
    count = 0
    for batch in dataloader:
        raw_items = batch['raw_items']
        input_ids = batch['input_ids']
        labels = batch['labels']
        num_options = batch['num_options']
        
        for i in range(len(raw_items)):
            if count >= num_examples:
                return
            
            item = raw_items[i]
            input_text = tokenizer.decode(input_ids[i], skip_special_tokens=True)
            label = labels[i].numpy()
            n_opts = num_options[i]
            
            logger.info(f"\n--- 示例 {count + 1} ---")
            logger.info(f"ID: {item['id']}")
            logger.info(f"输入文本 :\n{input_text}...")
            logger.info(f"选项数量: {n_opts}")
            logger.info(f"选项列表: {item['options']}")
            logger.info(f"目标分布: {dict(item['options_dist'])}")
            
            # 打印归一化后的标签分布
            label_dist = {}
            for j in range(n_opts):
                opt_letter = idx_to_option[j]
                label_dist[opt_letter] = f"{label[j]*100:.2f}%"
            logger.info(f"归一化后标签: {label_dist}")
            
            count += 1


def print_prediction_examples(examples: List[Dict], logger: logging.Logger):
    """
    打印预测结果示例
    
    Args:
        examples: 预测示例列表
        logger: 日志记录器
    """
    logger.info("=" * 50)
    logger.info("预测结果示例 (细粒度选项预测):")
    logger.info("=" * 50)
    
    # 选项索引到字母的映射
    idx_to_option = {i: chr(ord('A') + i) for i in range(26)}
    
    for i, example in enumerate(examples):
        item = example['raw_item']
        pred = example['prediction']
        label = example['label']
        n_opts = example['num_options']
        
        logger.info(f"\n--- 示例 {i + 1} ---")
        logger.info(f"ID: {item['id']}")
        logger.info(f"问题: {item['input'][:100]}...")
        logger.info(f"选项: {item['options']}")
        
        # 打印真实分布和预测分布
        logger.info("真实分布 vs 预测分布:")
        pred_valid = pred[:n_opts]
        label_valid = label[:n_opts]
        
        # 归一化
        if pred_valid.sum() > 0:
            pred_valid = pred_valid / pred_valid.sum()
        if label_valid.sum() > 0:
            label_valid = label_valid / label_valid.sum()
        
        for j in range(n_opts):
            opt_letter = idx_to_option[j]
            logger.info(f"  ({opt_letter}): 真实={label_valid[j]*100:.2f}%, 预测={pred_valid[j]*100:.2f}%")
        
        # 计算该样本的JSD
        jsd = 1.0 - distance.jensenshannon(label_valid, pred_valid)
        emd = wasserstein_distance(label_valid, pred_valid)
        logger.info(f"JSD得分: {jsd:.4f}, EMD: {emd:.4f}")


# ==================== 主函数 ====================

def main():
    """
    主函数 - 执行LoRA微调训练流程
    """
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="LoRA微调训练DeBERTa模型预测细粒度概率分布")
    parser.add_argument('--config', default="lora.json" ,  type=str, required=False, help='配置文件路径')
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 设置输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(config['output_dir'], f"lora_train_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置日志
    logger = setup_logger(output_dir)
    logger.info("开始LoRA微调训练")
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
    
    # 过滤缺少必须字段的样本
    required_keys = ['options', 'options_dist']
    train_data = filter_missing_fields(train_data, required_keys, "训练", logger)
    valid_data = filter_missing_fields(valid_data, required_keys, "验证", logger)
    test_data = filter_missing_fields(test_data, required_keys, "测试", logger)
    
    logger.info(f"过滤后训练集大小: {len(train_data)}")
    logger.info(f"过滤后验证集大小: {len(valid_data)}")
    logger.info(f"过滤后测试集大小: {len(test_data)}")
    
    # 分析选项数分布
    analyze_options_distribution(train_data, "训练", logger)
    analyze_options_distribution(valid_data, "验证", logger)
    analyze_options_distribution(test_data, "测试", logger)
    
    # ==================== 加载分词器和模型 ====================
    logger.info(f"加载基础模型: {config['base_model_path']}")
    
    # 加载分词器，关闭fast以避免byte fallback告警，并启用regex修复
    tokenizer = AutoTokenizer.from_pretrained(
        config['base_model_path'], use_fast=False, fix_mistral_regex=True
    )
    
    # 创建细粒度预测模型（仅用配置构建结构，后续手动加载全参训练好的encoder权重）
    model = FineGrainedDistributionModel(
        model_name_or_path=config['base_model_path'],
        max_num_options=config['max_num_options'],
        load_pretrained=False,
        temperature=config.get('temperature', 1.0)
    )

    # 若base_model_path指向全参训练的best_model，则加载encoder权重
    load_encoder_from_full_checkpoint(model, config['base_model_path'], logger)
    
    # 应用LoRA
    logger.info("应用LoRA...")
    model = apply_lora(model, config, logger)
    
    model.to(device)
    
    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"模型总参数量: {total_params:,}")
    logger.info(f"可训练参数量: {trainable_params:,}")
    logger.info(f"可训练参数占比: {trainable_params/total_params*100:.2f}%")
    
    # ==================== 创建数据集和数据加载器 ====================
    logger.info("创建数据集...")
    
    train_dataset = FineGrainedDataset(
        train_data, tokenizer, config['max_length'], config['max_num_options']
    )
    valid_dataset = FineGrainedDataset(
        valid_data, tokenizer, config['max_length'], config['max_num_options']
    )
    test_dataset = FineGrainedDataset(
        test_data, tokenizer, config['max_length'], config['max_num_options']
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
    
    # 只优化需要梯度的参数（LoRA参数 + 分类头）
    optimizer_params = [p for p in model.parameters() if p.requires_grad]
    
    optimizer = torch.optim.AdamW(
        optimizer_params,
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
    criterion = FineGrainedDistributionLoss(
        loss_type=config.get('loss_type', 'kl_mse'),
        kl_weight=config.get('kl_weight', 1.0),
        mse_weight=config.get('mse_weight', 0.5)
    )
    
    # ==================== 训练循环 ====================
    logger.info("开始LoRA微调训练...")
    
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
        
        # 打印按选项数的详细指标
        for key in sorted(valid_metrics.keys()):
            if key.startswith('jsd_') and key.endswith('opts'):
                logger.info(f"  {key}: {valid_metrics[key]:.4f}")
        
        # 保存最佳模型
        if valid_metrics['jsd'] > best_jsd:
            best_jsd = valid_metrics['jsd']
            best_epoch = epoch + 1
            
            best_model_path = os.path.join(output_dir, "best_model")
            os.makedirs(best_model_path, exist_ok=True)
            
            # 保存LoRA权重
            model.encoder.save_pretrained(os.path.join(best_model_path, "lora_weights"))
            
            # 保存分类头
            torch.save(
                model.classifier.state_dict(),
                os.path.join(best_model_path, "classifier.bin")
            )
            
            # 保存分词器
            tokenizer.save_pretrained(best_model_path)
            
            # 保存完整模型配置
            model_config = {
                'base_model_path': config['base_model_path'],
                'max_num_options': config['max_num_options'],
                'lora_config': {
                    'r': config['lora_r'],
                    'alpha': config['lora_alpha'],
                    'dropout': config['lora_dropout'],
                    'target_modules': config['lora_target_modules']
                }
            }
            with open(os.path.join(best_model_path, "model_config.json"), 'w') as f:
                json.dump(model_config, f, indent=2)
            
            logger.info(f"保存最佳模型到: {best_model_path}")
            logger.info(f"最佳JSD: {best_jsd:.4f} (Epoch {best_epoch})")
        
        # 定期保存检查点
        if (epoch + 1) % config.get('save_steps', 1) == 0:
            checkpoint_path = os.path.join(output_dir, f"checkpoint-epoch-{epoch + 1}")
            os.makedirs(checkpoint_path, exist_ok=True)
            
            # 保存LoRA权重
            model.encoder.save_pretrained(os.path.join(checkpoint_path, "lora_weights"))
            
            # 保存分类头和优化器状态
            torch.save({
                'epoch': epoch + 1,
                'classifier_state_dict': model.classifier.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_jsd': best_jsd,
            }, os.path.join(checkpoint_path, "training_state.pt"))
            
            logger.info(f"保存检查点到: {checkpoint_path}")
    
    # ==================== 测试评估 ====================
    logger.info("\n" + "=" * 50)
    logger.info("在测试集上评估...")
    logger.info("=" * 50)
    
    # 加载最佳模型
    best_model_path = os.path.join(output_dir, "best_model")
    
    # 重新创建模型并加载全参encoder权重（不直接加载HF权重，避免未匹配告警）
    model_for_eval = FineGrainedDistributionModel(
        model_name_or_path=config['base_model_path'],
        max_num_options=config['max_num_options'],
        load_pretrained=False,
        temperature=config.get('temperature', 1.0)
    )

    # 加载全参encoder权重
    load_encoder_from_full_checkpoint(model_for_eval, config['base_model_path'], logger)
    
    # 直接加载LoRA权重（无需再次apply_lora，以避免重复adapter告警）
    from peft import PeftModel
    model_for_eval.encoder = PeftModel.from_pretrained(
        model_for_eval.encoder,
        os.path.join(best_model_path, "lora_weights")
    )
    
    # 加载分类头
    model_for_eval.classifier.load_state_dict(
        torch.load(os.path.join(best_model_path, "classifier.bin"))
    )
    
    model_for_eval.to(device)
    logger.info(f"加载最佳模型完成")
    
    # 测试评估
    test_loss, test_metrics, test_examples = evaluate(
        model_for_eval, test_loader, criterion, device, logger,
        print_examples=config['print_predict_examples']
    )
    
    logger.info(f"测试损失: {test_loss:.4f}")
    logger.info(f"测试JSD: {test_metrics['jsd']:.4f} (±{test_metrics['jsd_std']:.4f})")
    logger.info(f"测试EMD: {test_metrics['emd']:.4f} (±{test_metrics['emd_std']:.4f})")
    
    # 打印按选项数的详细指标
    logger.info("\n按选项数的JSD得分:")
    for key in sorted(test_metrics.keys()):
        if key.startswith('jsd_') and key.endswith('opts'):
            logger.info(f"  {key}: {test_metrics[key]:.4f}")
    
    # ==================== 打印预测结果示例 ====================
    print_prediction_examples(test_examples, logger)
    
    # ==================== 保存最终结果 ====================
    results = {
        'best_epoch': best_epoch,
        'best_valid_jsd': best_jsd,
        'test_metrics': test_metrics,
        'config': config
    }
    
    results_path = os.path.join(output_dir, "results.json")
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    logger.info(f"\nLoRA微调训练完成！")
    logger.info(f"最佳验证JSD: {best_jsd:.4f} (Epoch {best_epoch})")
    logger.info(f"测试JSD: {test_metrics['jsd']:.4f}")
    logger.info(f"结果已保存至: {results_path}")
    logger.info(f"模型已保存至: {os.path.join(output_dir, 'best_model')}")


if __name__ == "__main__":
    # 设置环境变量 CUDA_VISIBLE_DEVICES=3
    # os.environ["CUDA_VISIBLE_DEVICES"] = "5"
    main()
