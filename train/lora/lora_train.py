# -*- coding: utf-8 -*-
"""
LoRA微调训练脚本 - 在全参训练后的模型基础上进行细粒度选项概率分布预测

本脚本用于在全参训练后的模型上应用LoRA微调，
训练目标是使模型能够准确预测细粒度选项（如A、B、C、D等）的概率分布

使用方法: python -m lora.lora_train --u 1 --loss kl_mse
"""

import os
import json
import argparse
import logging
import math
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover
    SummaryWriter = None
from transformers import (
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from peft import PeftModel
from tqdm import tqdm

from lora.dataset import FineGrainedCollator, FineGrainedDataset
from lora.model import (
    FineGrainedDistributionLoss,
    FineGrainedDistributionModel,
    apply_lora,
    compute_metrics,
    get_prediction_head_state,
    load_prediction_head_state,
)
from lora.lora_tools import (
    load_encoder_from_full_checkpoint,
    print_training_examples,
    print_prediction_examples,
)
from utils.myutils import   (
    analyze_class_distribution, # 分析类别分布
    filter_missing_fields, # 过滤缺失字段
    load_config, # 加载配置
    load_data, # 加载数据
    set_seed, # 设置随机种子
    setup_logger, # 设置日志记录器
)


def save_training_visualization(
    history: List[Dict[str, float]],
    output_dir: str,
    logger: logging.Logger,
    save_loss_curve: bool = True,
) -> None:
    """保存训练历史，并在可用时导出静态 loss 曲线。"""
    history_path = os.path.join(output_dir, "history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    logger.info(f"训练曲线数据已保存至: {history_path}")

    if not history or not save_loss_curve:
        return

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("未安装 matplotlib，跳过静态曲线导出（可使用 TensorBoard 查看实时曲线）")
        return

    epochs = [int(item["epoch"]) for item in history]
    train_losses = [float(item["train_loss"]) for item in history]
    valid_losses = [float(item["valid_loss"]) for item in history]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, marker="o", label="train_loss")
    plt.plot(epochs, valid_losses, marker="s", label="valid_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("LoRA Training/Validation Loss Curve")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    loss_plot_path = os.path.join(output_dir, "loss_curve.png")
    plt.savefig(loss_plot_path, dpi=200)
    plt.close()
    logger.info(f"静态 loss 曲线已保存至: {loss_plot_path}")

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
    max_grad_norm: float,
    gradient_accumulation_steps: int = 1,
    use_fp16: bool = False,
    use_bf16: bool = False,
    scaler: Optional[Any] = None,
    writer: Optional[Any] = None,
    global_step: int = 0,
) -> Tuple[float, int]:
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
    amp_enabled = (use_fp16 or use_bf16) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_grad_scaler = scaler is not None and use_fp16 and amp_enabled
    total_loss = 0.0
    num_steps = 0
    skipped_steps = 0
    optimizer.zero_grad(set_to_none=True)
    
    progress_bar = tqdm(dataloader, desc="Training", leave=False)
    
    for step, batch in enumerate(progress_bar):
        # 将数据移到设备
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        token_type_ids = batch.get('token_type_ids')
        labels = batch['labels'].to(device)
        num_options = batch['num_options']

        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)
        
        # 前向传播
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
            pred_probs = model(input_ids, attention_mask, token_type_ids, num_options)
            # 计算损失
            loss = criterion(pred_probs, labels, num_options)

        if not torch.isfinite(loss):
            skipped_steps += 1
            optimizer.zero_grad(set_to_none=True)
            if hasattr(model, 'stabilize_temperature_'):
                model.stabilize_temperature_()
            logger.warning(
                f"跳过非有限loss的batch: step={step + 1}, loss={loss.detach().cpu().item()}, temperature={model.get_temperature_value():.4f}"
            )
            continue

        loss_value = float(loss.detach().cpu().item())
        loss = loss / gradient_accumulation_steps
        
        # 反向传播
        if use_grad_scaler:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        should_step = ((step + 1) % gradient_accumulation_steps == 0) or ((step + 1) == len(dataloader))
        if should_step:
            if use_grad_scaler:
                scaler.unscale_(optimizer)

            # 梯度裁剪
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            if not torch.isfinite(grad_norm):
                skipped_steps += 1
                optimizer.zero_grad(set_to_none=True)
                if use_grad_scaler:
                    # unscale_ 已调用后若直接跳过，需要 update() 重置 scaler 内部状态
                    scaler.update()
                if hasattr(model, 'stabilize_temperature_'):
                    model.stabilize_temperature_()
                logger.warning(
                    f"跳过非有限梯度的batch: step={step + 1}, grad_norm={float(grad_norm.detach().cpu())}, temperature={model.get_temperature_value():.4f}"
                )
                continue

            # 更新参数
            if use_grad_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if hasattr(model, 'stabilize_temperature_'):
                model.stabilize_temperature_()

            global_step += 1
            if writer is not None:
                current_lrs = scheduler.get_last_lr()
                writer.add_scalar("train/loss_step", loss_value, global_step)
                if len(current_lrs) > 0:
                    writer.add_scalar("train/lr_lora", current_lrs[0], global_step)
                if len(current_lrs) > 1:
                    writer.add_scalar("train/lr_head", current_lrs[1], global_step)
        
        total_loss += loss_value
        num_steps += 1
        
        # 更新进度条
        progress_bar.set_postfix({'loss': f'{loss_value:.4f}'})
        
        # 定期打印日志
        if (step + 1) % logging_steps == 0:
            avg_loss = total_loss / max(num_steps, 1)
            current_lrs = ", ".join(f"{lr:.2e}" for lr in scheduler.get_last_lr())
            logger.info(f"Step {step + 1}, Average Loss: {avg_loss:.4f}, LRs: {current_lrs}, skipped: {skipped_steps}")

    if num_steps == 0:
        raise RuntimeError('当前epoch所有batch都产生了非有限loss/梯度，训练已中止；请检查学习率、温度和数据分布')
    
    return total_loss / num_steps, global_step


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    logger: logging.Logger,
    print_examples: int = 0,
    use_fp16: bool = False,
    use_bf16: bool = False,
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
    amp_enabled = (use_fp16 or use_bf16) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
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
            token_type_ids = batch.get('token_type_ids')
            labels = batch['labels'].to(device)
            num_options = batch['num_options']
            question_texts = batch['question_texts']
            option_texts = batch['option_texts']
            raw_items = batch['raw_items']

            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)
            
            # 前向传播
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
                pred_probs = model(input_ids, attention_mask, token_type_ids, num_options)
            if not torch.isfinite(pred_probs).all():
                logger.warning("评估阶段检测到非有限预测概率，已回退为有限值继续计算")
                pred_probs = torch.nan_to_num(pred_probs, nan=0.0, posinf=1.0, neginf=0.0)
            
            # 计算损失
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
                loss = criterion(pred_probs, labels, num_options)
            if not torch.isfinite(loss):
                logger.warning("评估阶段检测到非有限loss，该batch损失按0处理继续执行")
                loss = torch.zeros((), device=device)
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
                        'question_text': question_texts[i],
                        'option_texts': option_texts[i],
                        'prediction': pred_probs_np[i],
                        'label': labels_np[i],
                        'num_options': num_options[i]
                    })
    
    # 计算评估指标
    metrics = compute_metrics(all_predictions, all_labels, all_num_options)
    
    return total_loss / max(num_steps, 1), metrics, examples

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(BASE_DIR, "lora.json")
SUPPORTED_LOSSES = ["jsd", "kl_mse", "cross_entropy"]
SUPPORTED_MIXED_PRECISION = ["none", "fp16", "bf16"]


def create_grad_scaler(enabled: bool):
    """兼容不同 PyTorch 版本的 GradScaler 构造方式。"""
    torch_amp = getattr(torch, "amp", None)
    if torch_amp is not None and hasattr(torch_amp, "GradScaler"):
        return torch_amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def resolve_mixed_precision_mode(
    config: Dict[str, Any],
    model: nn.Module,
    device: torch.device,
    logger: logging.Logger,
) -> Tuple[str, bool, bool]:
    """解析并校验混合精度模式，返回 (mode, use_fp16, use_bf16)。"""
    mode = str(config.get("mixed_precision", "none")).strip().lower()
    if mode not in SUPPORTED_MIXED_PRECISION:
        raise ValueError(
            f"mixed_precision 配置无效: {mode}，可选值: {SUPPORTED_MIXED_PRECISION}"
        )

    if device.type != "cuda":
        if mode != "none":
            logger.warning(
                f"当前设备不是CUDA，mixed_precision={mode} 已自动禁用"
            )
        return mode, False, False

    use_fp16 = mode == "fp16"
    use_bf16 = mode == "bf16"
    if use_fp16:
        first_float_param = next((p for p in model.parameters() if p.is_floating_point()), None)
        if first_float_param is not None and first_float_param.dtype == torch.bfloat16:
            logger.warning("配置 mixed_precision=fp16 但模型参数为 bfloat16，已自动切换为 bf16")
            mode = "bf16"
            use_fp16 = False
            use_bf16 = True

    return mode, use_fp16, use_bf16


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="lora训练细粒度选项")
    parser.add_argument("--config", type=str, help="配置文件路径")
    parser.add_argument(
        "--lr",
        dest="lr",
        type=float,
        help=(
            f"覆盖 {DEFAULT_CONFIG_PATH} 中的学习率。"
            "会同步覆盖 learning_rate / lora_learning_rate，"
            "并按原有比例更新 classifier_learning_rate。"
        ),
    )
    parser.add_argument("--u", type=int, default=1, help="使用的 GPU 编号，默认值为 1")
    parser.add_argument(
        "--loss",
        dest="loss",
        type=str,
        choices=SUPPORTED_LOSSES,
        metavar="LOSS",
        help=(
            "覆盖配置文件中的损失函数。"
            f"可选: {{{', '.join(SUPPORTED_LOSSES)}}}。"
        ),
    )
    parser.add_argument(
        "--epochs",
        dest="epochs",
        type=int,
        help="覆盖配置文件中的训练轮次",
    )
    parser.add_argument(
        "--full-model",
        dest="full_model",
        type=str,
        help="覆盖配置文件中的 base_model_path",
    )
    parser.add_argument(
        "--output",
        dest="output",
        type=str,
        help="覆盖配置文件中的输出目录前缀（会在其下创建带时间戳的子目录）",
    )
    parser.add_argument("--seed", type=int, help="覆盖配置文件中的随机种子")
    parser.add_argument(
        "--mixed_precision",
        type=str,
        choices=SUPPORTED_MIXED_PRECISION,
        help=(
            "覆盖配置文件中的 mixed_precision。"
            f"可选: {{{', '.join(SUPPORTED_MIXED_PRECISION)}}}。"
        ),
    )
    return parser.parse_args()


def resolve_config(args: argparse.Namespace) -> Tuple[Dict, str]:
    """根据命令行参数加载并返回配置。"""
    config_path = args.config or DEFAULT_CONFIG_PATH
    config = load_config(config_path)

    if args.lr is not None:
        original_lora_lr = config.get("lora_learning_rate", config.get("learning_rate", args.lr))
        original_classifier_lr = config.get("classifier_learning_rate")

        # 保持分类头与LoRA的相对学习率比例，确保扫学习率时两组参数都会同步变化
        classifier_multiplier = config.get("classifier_lr_multiplier")
        if (
            original_classifier_lr is not None
            and original_lora_lr is not None
            and float(original_lora_lr) > 0
        ):
            classifier_multiplier = float(original_classifier_lr) / float(original_lora_lr)
        if classifier_multiplier is None:
            classifier_multiplier = 5.0

        config["learning_rate"] = args.lr
        config["lora_learning_rate"] = args.lr
        config["classifier_lr_multiplier"] = classifier_multiplier
        config["classifier_learning_rate"] = args.lr * classifier_multiplier

    if args.output is not None:
        config["output_dir"] = args.output  # 覆盖配置文件里的输出目录前缀
        
    if args.loss is not None:
        config["loss_type"] = args.loss

    if args.epochs is not None:
        config["num_epochs"] = args.epochs

    if args.full_model is not None:
        config["base_model_path"] = args.full_model  # 覆盖配置文件里的地址

    if args.seed is not None:
        config["seed"] = args.seed

    if args.mixed_precision is not None:
        config["mixed_precision"] = args.mixed_precision

    # 向后兼容旧字段 fp16，并将结果显式写回 mixed_precision。
    if "mixed_precision" not in config:
        if "fp16" in config:
            config["mixed_precision"] = "fp16" if bool(config.get("fp16", False)) else "none"
        else:
            config["mixed_precision"] = "none"


    return config, config_path


def resolve_device(gpu_index: int) -> torch.device:
    """根据命令行参数选择运行设备。"""
    if not torch.cuda.is_available():
        return torch.device("cpu")

    if gpu_index < 0 or gpu_index >= torch.cuda.device_count():
        raise ValueError(
            f"GPU 编号 {gpu_index} 超出范围，当前可用 GPU 数量为 {torch.cuda.device_count()}"
        )

    device = torch.device(f"cuda:{gpu_index}")
    torch.cuda.set_device(device)
    return device


# ==================== 主函数 ====================

def main():
    """
    主函数 - 执行LoRA微调训练流程
    """
    # 解析命令行参数
    args = parse_args()
    config, config_path = resolve_config(args)
    
    # 设置输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(config['output_dir'], f"lora_train_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置日志
    logger = setup_logger(output_dir)
    logger.info("开始LoRA微调训练")
    logger.info(f"配置文件: {config_path}")
    if args.lr is not None:
        logger.info(
            "检测到 --lr 覆盖: learning_rate/lora_learning_rate=%.2e, classifier_learning_rate=%.2e",
            config["lora_learning_rate"],
            config["classifier_learning_rate"],
        )
    logger.info(f"配置内容: {json.dumps(config, indent=2, ensure_ascii=False)}")

    writer = None
    tb_enable = bool(config.get("tb_enable", True))
    tb_log_subdir = config.get("tb_log_subdir", "tb")
    tb_log_dir = os.path.join(output_dir, tb_log_subdir)
    if tb_enable and SummaryWriter is not None:
        writer = SummaryWriter(log_dir=tb_log_dir)
        logger.info(f"TensorBoard 日志目录: {tb_log_dir}")
    elif tb_enable:
        logger.warning("未安装 tensorboard，跳过实时可视化日志写入")
    else:
        logger.info("已关闭 TensorBoard 日志写入（tb_enable=false）")
    
    # 保存配置到输出目录
    config_save_path = os.path.join(output_dir, "config.json")
    with open(config_save_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    logger.info(f"配置已保存至: {config_save_path}")
    
    # 设置随机种子
    set_seed(config['seed'])
    logger.info(f"随机种子: {config['seed']}")
    
    # 设置设备
    device = resolve_device(args.u)
    logger.info(f"使用设备: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(device)}")
        logger.info(f"GPU内存: {torch.cuda.get_device_properties(device).total_memory / 1024**3:.2f} GB")

    
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

    gradient_accumulation_steps = max(1, int(config.get('gradient_accumulation_steps', 1)))
    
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
    analyze_class_distribution(train_data, "训练", logger)
    analyze_class_distribution(valid_data, "验证", logger)
    analyze_class_distribution(test_data, "测试", logger)
    
    # ==================== 加载分词器和模型 ====================
    logger.info(f"加载基础模型: {config['base_model_path']}")
    
    # 加载分词器，关闭fast以避免byte fallback告警，并启用regex修复
    tokenizer = AutoTokenizer.from_pretrained(config['base_model_path'], use_fast=False)
    
    # 创建细粒度预测模型（仅用配置构建结构，后续手动加载全参训练好的encoder权重）
    model = FineGrainedDistributionModel(
        model_name_or_path=config['base_model_path'],
        max_num_options=config['max_num_options'],
        load_pretrained=False,
        temperature=config.get('temperature', 1.0),
        classifier_hidden_dim=config.get('classifier_hidden_dim', 256),
        temperature_min=config.get('temperature_min', 0.2),
        temperature_max=config.get('temperature_max', 5.0)
    )
    logger.info(f"LoRA backbone类型: {model.backbone_type}, model_type={model.config.model_type}")

    # 若base_model_path指向全参训练的best_model，则加载encoder权重
    load_encoder_from_full_checkpoint(model, config['base_model_path'], logger)
    
    # 应用LoRA
    logger.info("应用LoRA...")
    model = apply_lora(model, config, logger)

    if bool(config.get('gradient_checkpointing', False)):
        model.enable_gradient_checkpointing(logger)
    
    model.to(device)

    precision_mode, use_fp16, use_bf16 = resolve_mixed_precision_mode(
        config=config,
        model=model,
        device=device,
        logger=logger,
    )
    config['mixed_precision'] = precision_mode
    scaler = create_grad_scaler(enabled=use_fp16)

    logger.info(f"梯度累积步数: {gradient_accumulation_steps}")
    logger.info(f"混合精度训练: {precision_mode}")
    logger.info(f"梯度检查点: {bool(config.get('gradient_checkpointing', False))}")
    
    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"模型总参数量: {total_params:,}")
    logger.info(f"可训练参数量: {trainable_params:,}")
    logger.info(f"可训练参数占比: {trainable_params/total_params*100:.2f}%")
    
    # ==================== 创建数据集和数据加载器 ====================
    logger.info("创建数据集...")

    collator = FineGrainedCollator(tokenizer, config['max_length'])
    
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
        collate_fn=collator,
        pin_memory=True
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['dataloader_num_workers'],
        collate_fn=collator,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['dataloader_num_workers'],
        collate_fn=collator,
        pin_memory=True
    )
    
    # ==================== 打印训练数据示例 ====================
    print_training_examples(
        train_loader, config['print_train_examples'], logger
    )
    
    # ==================== 设置优化器和学习率调度器 ====================
    logger.info("设置优化器和学习率调度器...")
    
    # 将LoRA参数与新初始化的预测头拆成不同学习率组
    lora_learning_rate = config.get('lora_learning_rate', config['learning_rate'])
    classifier_learning_rate = config.get(
        'classifier_learning_rate',
        config['learning_rate'] * config.get('classifier_lr_multiplier', 5.0)
    )

    lora_params = [param for _, param in model.encoder.named_parameters() if param.requires_grad]
    head_params = [param for name, param in model.named_parameters() if param.requires_grad and not name.startswith('encoder.')]

    if not lora_params:
        raise ValueError('未找到可训练的LoRA参数，请检查LoRA配置是否生效')
    if not head_params:
        raise ValueError('未找到可训练的分类头参数，请检查模型结构初始化是否成功')
    
    optimizer = torch.optim.AdamW(
        [
            {
                'params': lora_params,
                'lr': lora_learning_rate,
                'weight_decay': config['weight_decay'],
            },
            {
                'params': head_params,
                'lr': classifier_learning_rate,
                'weight_decay': 0.0,
            },
        ]
    )

    logger.info(f"LoRA学习率: {lora_learning_rate:.2e}, 参数量: {sum(p.numel() for p in lora_params):,}")
    logger.info(f"分类头学习率: {classifier_learning_rate:.2e}, 参数量: {sum(p.numel() for p in head_params):,}, weight_decay: 0.0")
    
    updates_per_epoch = math.ceil(len(train_loader) / gradient_accumulation_steps)
    total_steps = updates_per_epoch * config['num_epochs']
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
    global_step = 0
    history: List[Dict[str, float]] = []
    
    for epoch in range(config['num_epochs']):
        logger.info(f"\n{'='*50}")
        logger.info(f"Epoch {epoch + 1}/{config['num_epochs']}")
        logger.info(f"{'='*50}")
        
        # 训练
        train_loss, global_step = train_epoch(
            model, train_loader, optimizer, scheduler, criterion,
            device, logger, config['logging_steps'], config['max_grad_norm'],
            gradient_accumulation_steps=gradient_accumulation_steps,
            use_fp16=use_fp16,
            use_bf16=use_bf16,
            scaler=scaler,
            writer=writer, global_step=global_step,
        )
        logger.info(f"训练损失: {train_loss:.4f}")
        logger.info(f"当前可学习温度: {model.get_temperature_value():.4f}")
        
        # 验证
        valid_loss, valid_metrics, _ = evaluate(
            model, valid_loader, criterion, device, logger,
            use_fp16=use_fp16,
            use_bf16=use_bf16,
        )
        logger.info(f"验证损失: {valid_loss:.4f}")
        logger.info(f"验证JSD: {valid_metrics['jsd']:.4f} (±{valid_metrics['jsd_std']:.4f})")
        logger.info(f"验证EMD: {valid_metrics['emd']:.4f} (±{valid_metrics['emd_std']:.4f})")

        if writer is not None:
            writer.add_scalar("epoch/train_loss", train_loss, epoch + 1)
            writer.add_scalar("epoch/valid_loss", valid_loss, epoch + 1)
            writer.add_scalar("epoch/valid_jsd", valid_metrics["jsd"], epoch + 1)
            writer.add_scalar("epoch/valid_emd", valid_metrics["emd"], epoch + 1)

        history.append(
            {
                "epoch": epoch + 1,
                "global_step": global_step,
                "train_loss": float(train_loss),
                "valid_loss": float(valid_loss),
                "valid_jsd": float(valid_metrics["jsd"]),
                "valid_emd": float(valid_metrics["emd"]),
            }
        )
        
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
                get_prediction_head_state(model),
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
                },
                'classifier_hidden_dim': config.get('classifier_hidden_dim', 256),
                'temperature_bounds': {
                    'min': config.get('temperature_min', 0.2),
                    'max': config.get('temperature_max', 5.0),
                },
                'learned_temperature': model.get_temperature_value(),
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
                'prediction_head_state_dict': get_prediction_head_state(model),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_jsd': best_jsd,
            }, os.path.join(checkpoint_path, "training_state.pt"))
            
            logger.info(f"保存检查点到: {checkpoint_path}")
    
    # ==================== 测试评估 ====================
    logger.info("\n" + "=" * 50)
    logger.info("在测试集上评估...")
    logger.info("=" * 50)

    del model
    del optimizer
    del scheduler
    torch.cuda.empty_cache()  # 清空 PyTorch 的显存缓存

    logger.info(f"已释放训练模型显存，当前显存占用: "
                f"{torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB")

    # 加载最佳模型
    best_model_path = os.path.join(output_dir, "best_model")
    
    # 重新创建模型并加载全参encoder权重（不直接加载HF权重，避免未匹配告警）
    model_for_eval = FineGrainedDistributionModel(
        model_name_or_path=config['base_model_path'],
        max_num_options=config['max_num_options'],
        load_pretrained=False,
        temperature=config.get('temperature', 1.0),
        classifier_hidden_dim=config.get('classifier_hidden_dim', 256),
        temperature_min=config.get('temperature_min', 0.2),
        temperature_max=config.get('temperature_max', 5.0)
    )

    # 加载全参encoder权重
    load_encoder_from_full_checkpoint(model_for_eval, config['base_model_path'], logger)
    
    # 直接加载LoRA权重（无需再次apply_lora，以避免重复adapter告警）
    model_for_eval.encoder = PeftModel.from_pretrained(
        model_for_eval.encoder,
        os.path.join(best_model_path, "lora_weights")
    )
    
    # 加载分类头
    prediction_head_state = torch.load(
        os.path.join(best_model_path, "classifier.bin"),
        map_location='cpu'
    )
    load_prediction_head_state(model_for_eval, prediction_head_state)
    
    model_for_eval.to(device)
    logger.info(f"加载最佳模型完成")
    logger.info(f"最佳模型可学习温度: {model_for_eval.get_temperature_value():.4f}")
    
    # 测试评估
    test_loss, test_metrics, test_examples = evaluate(
        model_for_eval, test_loader, criterion, device, logger,
        print_examples=config['print_predict_examples'],
        use_fp16=use_fp16,
        use_bf16=use_bf16,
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
        'learned_temperature': model_for_eval.get_temperature_value(),
        'test_metrics': test_metrics,
        'config': config
    }
    
    results_path = os.path.join(output_dir, "results.json")
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    save_training_visualization(
        history,
        output_dir,
        logger,
        save_loss_curve=bool(config.get("plot_after_train", True)),
    )
    if writer is not None:
        writer.close()
    
    logger.info(f"\nLoRA微调训练完成！")
    logger.info(f"最佳验证JSD: {best_jsd:.4f} (Epoch {best_epoch})")
    logger.info(f"测试JSD: {test_metrics['jsd']:.4f}")
    logger.info(f"结果已保存至: {results_path}")
    logger.info(f"模型已保存至: {os.path.join(output_dir, 'best_model')}")


if __name__ == "__main__":
    # 设置环境变量 CUDA_VISIBLE_DEVICES=3
    # os.environ["CUDA_VISIBLE_DEVICES"] = "5"
    main()
