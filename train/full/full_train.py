#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全参数训练脚本 - 训练文本编码模型预测粗粒度选项概率分布。

使用方法:
1. python  -m full.full_train --config full.json --u 1
2. python  -m full.full_train --learning_rate 1e-6 --loss_type jsd --u 1
"""

import argparse
import json
import logging
import math
import os
import sys
import textwrap
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover
    SummaryWriter = None

from full.model import (
    DistributionLoss,
    DistributionPredictionModel,
    compute_metrics,
    print_prediction_examples,
    print_training_examples,
)

from full.dataset import CoarseGrainedDataset, MultipleChoiceCollator

from utils.myutils import (
    analyze_class_distribution,
    filter_missing_fields,
    load_config,
    load_data,
    set_seed,
    setup_logger,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(BASE_DIR, "full.json")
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


def save_training_visualization(history: List[Dict[str, float]], output_dir: str, logger: logging.Logger) -> None:
    """保存训练历史并尝试导出 loss 可视化图片。"""
    history_path = os.path.join(output_dir, "history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    logger.info(f"训练曲线数据已保存至: {history_path}")

    if not history:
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
    plt.title("Training/Validation Loss Curve")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    loss_plot_path = os.path.join(output_dir, "loss_curve.png")
    plt.savefig(loss_plot_path, dpi=200)
    plt.close()
    logger.info(f"静态 loss 曲线已保存至: {loss_plot_path}")

def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="全参数训练模型预测粗粒度概率分布",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(f"""
                示例:
                  # 使用配置文件训练
                  python full_train.py --config full.json

                  # 覆盖默认配置中的参数
                  python full_train.py --learning_rate 1e-5 --loss_type kl_mse --num_epochs 20 --u 0

                  # 使用默认配置（{DEFAULT_CONFIG_PATH}）
                  python full_train.py
            """),
    )
    parser.add_argument("--config", type=str, help="配置文件路径")
    parser.add_argument("--model_name", type=str, help="覆盖配置文件中的 model_name")
    parser.add_argument("--output_dir", type=str, help="覆盖配置文件中的 output_dir")
    parser.add_argument(
        "--lr",
        dest="lr",
        type=float,
        help="覆盖配置文件中的 learning_rate",
    )
    parser.add_argument("--u", type=int, default=1, help="使用的 GPU 编号，默认值为 1")
    parser.add_argument("--seed", type=int, help="覆盖配置文件中的 seed")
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
        help="覆盖配置文件中的 num_epochs",
    )
    parser.add_argument(
        "--early_stopping_patience",
        type=int,
        help="覆盖配置文件中的 early_stopping_patience（连续多少个 epoch 无提升后提前停止）",
    )
    parser.add_argument(
        "--early_stopping_min_delta",
        type=float,
        help="覆盖配置文件中的 early_stopping_min_delta（判定为提升所需的最小 JSD 增量）",
    )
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


def resolve_config(args: argparse.Namespace) -> Tuple[Dict, str, Dict[str, Any]]:
    """根据命令行参数加载并返回配置。"""
    config_path = args.config or DEFAULT_CONFIG_PATH
    config = load_config(config_path)
    cli_overrides: Dict[str, Any] = {}

    if args.model_name is not None:
        config["model_name"] = args.model_name
        cli_overrides["model_name"] = args.model_name

    if args.output_dir is not None:
        config["output_dir"] = args.output_dir
        cli_overrides["output_dir"] = args.output_dir

    if args.loss is not None:
        config["loss_type"] = args.loss
        cli_overrides["loss_type"] = args.loss

    if args.lr is not None:
        config["learning_rate"] = args.lr
        cli_overrides["learning_rate"] = args.lr

    if args.epochs is not None:
        config["num_epochs"] = args.epochs
        cli_overrides["num_epochs"] = args.epochs

    if args.seed is not None:
        config["seed"] = args.seed
        cli_overrides["seed"] = args.seed

    if args.early_stopping_patience is not None:
        config["early_stopping_patience"] = args.early_stopping_patience
        cli_overrides["early_stopping_patience"] = args.early_stopping_patience

    if args.early_stopping_min_delta is not None:
        config["early_stopping_min_delta"] = args.early_stopping_min_delta
        cli_overrides["early_stopping_min_delta"] = args.early_stopping_min_delta

    if args.mixed_precision is not None:
        config["mixed_precision"] = args.mixed_precision
        cli_overrides["mixed_precision"] = args.mixed_precision

    # 向后兼容旧字段 fp16，并将结果显式写回 mixed_precision。
    if "mixed_precision" not in config:
        if "fp16" in config:
            config["mixed_precision"] = "fp16" if bool(config.get("fp16", False)) else "none"
        else:
            config["mixed_precision"] = "none"

    return config, config_path, cli_overrides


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
    """训练一个 epoch。"""
    model.train()
    amp_enabled = (use_fp16 or use_bf16) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_grad_scaler = scaler is not None and use_fp16 and amp_enabled
    total_loss = 0.0
    num_steps = 0
    skipped_steps = 0
    optimizer.zero_grad(set_to_none=True)

    interval_seq_len_sum = 0.0
    interval_peak_memory_sum = 0.0
    interval_steps = 0
    interval_max_seq_len = 0
    interval_max_peak_memory = 0.0

    progress_bar = tqdm(dataloader, desc="Training", leave=False)

    for step, batch in enumerate(progress_bar):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        choice_mask = batch["choice_mask"].to(device)
        labels = batch["labels"].to(device)
        actual_num_classes = batch["actual_num_classes"]

        model_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "choice_mask": choice_mask,
        }
        if "token_type_ids" in batch:
            model_inputs["token_type_ids"] = batch["token_type_ids"].to(device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
            _, pred_probs = model(**model_inputs)
            loss = criterion(pred_probs, labels, actual_num_classes)

        if not torch.isfinite(loss):
            skipped_steps += 1
            optimizer.zero_grad(set_to_none=True)
            logger.warning(
                f"跳过非有限loss的batch: step={step + 1}, loss={loss.detach().cpu().item()}"
            )
            continue

        loss_value = float(loss.detach().cpu().item())
        loss = loss / gradient_accumulation_steps

        if use_grad_scaler:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        should_step = ((step + 1) % gradient_accumulation_steps == 0) or ((step + 1) == len(dataloader))
        if should_step:
            if use_grad_scaler:
                scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            if torch.is_tensor(grad_norm):
                grad_norm_value = float(grad_norm.detach().cpu().item())
            else:
                grad_norm_value = float(grad_norm)

            if not math.isfinite(grad_norm_value):
                skipped_steps += 1
                optimizer.zero_grad(set_to_none=True)
                if use_grad_scaler:
                    # 如果在 unscale_ 之后跳过本步，需要 update 以重置 scaler 状态。
                    scaler.update()
                logger.warning(
                    f"跳过非有限梯度的batch: step={step + 1}, grad_norm={grad_norm_value}"
                )
                continue

            if use_grad_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            if writer is not None:
                writer.add_scalar("train/loss_step", loss_value, global_step)
                writer.add_scalar("train/lr", scheduler.get_last_lr()[0], global_step)

        total_loss += loss_value
        num_steps += 1

        batch_seq_len = input_ids.size(-1)
        peak_memory_gb = 0.0
        if device.type == "cuda":
            peak_memory_gb = torch.cuda.max_memory_allocated(device) / 1024**3

        interval_seq_len_sum += batch_seq_len
        interval_peak_memory_sum += peak_memory_gb
        interval_steps += 1
        interval_max_seq_len = max(interval_max_seq_len, batch_seq_len)
        interval_max_peak_memory = max(interval_max_peak_memory, peak_memory_gb)

        progress_bar.set_postfix({"loss": f"{loss_value:.4f}"})

        if (step + 1) % logging_steps == 0:
            avg_loss = total_loss / num_steps
            interval_avg_seq_len = interval_seq_len_sum / max(interval_steps, 1)
            interval_avg_peak_memory = interval_peak_memory_sum / max(interval_steps, 1)
            logger.info(
                f"Step {step + 1}, Average Loss: {avg_loss:.4f}, LR: {scheduler.get_last_lr()[0]:.2e}, "
                f"Avg Seq Len: {interval_avg_seq_len:.1f}, Max Seq Len: {interval_max_seq_len}, "
                f"Avg Peak Memory: {interval_avg_peak_memory:.2f} GB, Max Peak Memory: {interval_max_peak_memory:.2f} GB, "
                f"skipped: {skipped_steps}"
            )
            interval_seq_len_sum = 0.0
            interval_peak_memory_sum = 0.0
            interval_steps = 0
            interval_max_seq_len = 0
            interval_max_peak_memory = 0.0

    if num_steps == 0:
        raise RuntimeError("当前epoch所有batch都产生了非有限loss/梯度，训练已中止；请检查学习率、混合精度与数据分布")

    if interval_steps > 0:
        avg_loss = total_loss / num_steps
        interval_avg_seq_len = interval_seq_len_sum / interval_steps
        interval_avg_peak_memory = interval_peak_memory_sum / interval_steps
        logger.info(
            f"Step {num_steps}, Average Loss: {avg_loss:.4f}, LR: {scheduler.get_last_lr()[0]:.2e}, "
            f"Avg Seq Len: {interval_avg_seq_len:.1f}, Max Seq Len: {interval_max_seq_len}, "
            f"Avg Peak Memory: {interval_avg_peak_memory:.2f} GB, Max Peak Memory: {interval_max_peak_memory:.2f} GB, "
            f"skipped: {skipped_steps}"
        )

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
    """评估模型。"""
    model.eval()
    amp_enabled = (use_fp16 or use_bf16) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    total_loss = 0.0
    num_steps = 0
    logged_nonfinite_pred = False
    logged_nonfinite_loss = False

    all_predictions = []
    all_labels = []
    all_actual_num_classes = []
    examples = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            choice_mask = batch["choice_mask"].to(device)
            labels = batch["labels"].to(device)
            actual_num_classes = batch["actual_num_classes"]
            raw_items = batch["raw_items"]
            question_texts = batch["question_texts"]
            choice_texts = batch["choice_texts"]
            class_names = batch["class_names"]

            model_inputs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "choice_mask": choice_mask,
            }
            if "token_type_ids" in batch:
                model_inputs["token_type_ids"] = batch["token_type_ids"].to(device)

            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
                _, pred_probs = model(**model_inputs)
            if not torch.isfinite(pred_probs).all():
                if not logged_nonfinite_pred:
                    logger.warning("评估阶段检测到非有限预测概率，已回退为有限值继续计算")
                    logged_nonfinite_pred = True
                pred_probs = torch.nan_to_num(pred_probs, nan=0.0, posinf=1.0, neginf=0.0)

            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
                loss = criterion(pred_probs, labels, actual_num_classes)
            if not torch.isfinite(loss):
                if not logged_nonfinite_loss:
                    logger.warning("评估阶段检测到非有限loss，该batch损失按0处理继续执行")
                    logged_nonfinite_loss = True
                loss = torch.zeros((), device=device)

            total_loss += loss.item()
            num_steps += 1

            pred_probs_np = pred_probs.cpu().numpy()
            labels_np = labels.cpu().numpy()

            for i in range(len(pred_probs_np)):
                all_predictions.append(pred_probs_np[i])
                all_labels.append(labels_np[i])
                all_actual_num_classes.append(actual_num_classes[i])

                if len(examples) < print_examples:
                    examples.append(
                        {
                            "raw_item": raw_items[i],
                            "question_text": question_texts[i],
                            "choice_texts": choice_texts[i],
                            "class_names": class_names[i],
                            "prediction": pred_probs_np[i],
                            "label": labels_np[i],
                            "actual_num_classes": actual_num_classes[i],
                        }
                    )

    metrics = compute_metrics(all_predictions, all_labels, all_actual_num_classes)

    return total_loss / max(num_steps, 1), metrics, examples


def main():
    """执行完整训练流程。"""
    args = parse_args()
    config, config_path, cli_overrides = resolve_config(args)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(config["output_dir"], f"full_train_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)

    logger = setup_logger(output_dir)
    logger.info("开始全参数训练")
    logger.info(f"配置文件: {config_path}")
    logger.info(f"指定 GPU 编号: {args.u}")
    if cli_overrides:
        logger.info(f"命令行覆盖字段: {json.dumps(cli_overrides, ensure_ascii=False)}")
    else:
        logger.info("命令行未覆盖配置字段，使用配置文件原始值")
    logger.info(f"配置内容: {json.dumps(config, indent=2, ensure_ascii=False)}")

    writer = None
    tb_log_dir = os.path.join(output_dir, "tb")
    if SummaryWriter is not None:
        writer = SummaryWriter(log_dir=tb_log_dir)
        logger.info(f"TensorBoard 日志目录: {tb_log_dir}")
    else:
        logger.warning("未安装 tensorboard，跳过实时可视化日志写入")

    config_save_path = os.path.join(output_dir, "config.json")
    with open(config_save_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    logger.info(f"配置已保存至: {config_save_path}")

    set_seed(config["seed"])
    logger.info(f"随机种子: {config['seed']}")

    device = resolve_device(args.u)
    logger.info(f"使用设备: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(device)}")
        logger.info(f"GPU内存: {torch.cuda.get_device_properties(device).total_memory / 1024**3:.2f} GB")

    logger.info("加载数据集...")
    train_data = load_data(config["train_data_path"])
    valid_data = load_data(config["valid_data_path"])
    test_data = load_data(config["test_data_path"])

    logger.info(f"训练集大小: {len(train_data)}")
    logger.info(f"验证集大小: {len(valid_data)}")
    logger.info(f"测试集大小: {len(test_data)}")

    required_keys = ["instruction", "input", "options", "new_point", "new_options_dist"]
    train_data = filter_missing_fields(train_data, required_keys, "训练", logger)
    valid_data = filter_missing_fields(valid_data, required_keys, "验证", logger)
    test_data = filter_missing_fields(test_data, required_keys, "测试", logger)

    logger.info(f"过滤后训练集大小: {len(train_data)}")
    logger.info(f"过滤后验证集大小: {len(valid_data)}")
    logger.info(f"过滤后测试集大小: {len(test_data)}")

    max_num_classes_in_data = max(
        max(len(item["new_point"]) for item in train_data),
        max(len(item["new_point"]) for item in valid_data),
        max(len(item["new_point"]) for item in test_data),
    )
    configured_num_classes = config.get("num_classes")
    logger.info(f"数据中的最大粗粒度类别数: {max_num_classes_in_data}")
    if configured_num_classes is not None:
        logger.info(
            f"配置中的 num_classes={configured_num_classes} 仅作为兼容字段保留，当前脚本按样本实际类别数动态处理"
        )

    analyze_class_distribution(train_data, "训练", logger)
    analyze_class_distribution(valid_data, "验证", logger)
    analyze_class_distribution(test_data, "测试", logger)

    logger.info(f"加载分词器: {config['model_name']}")
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], use_fast=False)

    model_num_classes = config.get("num_classes", max_num_classes_in_data)
    logger.info(f"加载模型: {config['model_name']}")
    model = DistributionPredictionModel(model_name=config["model_name"], num_classes=model_num_classes)
    logger.info(f"模型后端: {model.backbone_type}")
    if model.fallback_reason:
        logger.info(f"模型后端回退原因: {model.fallback_reason}")
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"模型总参数量: {total_params:,}")
    logger.info(f"可训练参数量: {trainable_params:,}")

    logger.info("创建数据集...")
    train_dataset = CoarseGrainedDataset(train_data, tokenizer, config["max_length"], config.get("num_classes"))
    valid_dataset = CoarseGrainedDataset(valid_data, tokenizer, config["max_length"], config.get("num_classes"))
    test_dataset = CoarseGrainedDataset(test_data, tokenizer, config["max_length"], config.get("num_classes"))
    collator = MultipleChoiceCollator(tokenizer=tokenizer, max_length=config["max_length"], num_classes=config.get("num_classes"))

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["dataloader_num_workers"],
        collate_fn=collator,
        pin_memory=True,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["dataloader_num_workers"],
        collate_fn=collator,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["dataloader_num_workers"],
        collate_fn=collator,
        pin_memory=True,
    )

    print_training_examples(train_loader, tokenizer, config["print_train_examples"], logger)

    logger.info("设置优化器和学习率调度器...")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    gradient_accumulation_steps = max(1, int(config.get("gradient_accumulation_steps", 1)))
    precision_mode, use_fp16, use_bf16 = resolve_mixed_precision_mode(
        config=config,
        model=model,
        device=device,
        logger=logger,
    )
    config["mixed_precision"] = precision_mode

    if config.get("gradient_checkpointing", True):
        model.enable_gradient_checkpointing()
        logger.info("已启用 gradient checkpointing")
    logger.info(f"梯度累计步数: {gradient_accumulation_steps}")
    logger.info(f"混合精度训练: {precision_mode}")

    total_steps = math.ceil(len(train_loader) / gradient_accumulation_steps) * config["num_epochs"]
    warmup_steps = int(total_steps * config["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    logger.info(f"总训练步数: {total_steps}")
    logger.info(f"预热步数: {warmup_steps}")

    criterion = DistributionLoss(loss_type=config.get("loss_type", "kl_mse"))
    scaler = create_grad_scaler(enabled=use_fp16)

    logger.info("开始训练...")
    best_jsd = 0.0
    best_epoch = 0
    best_model_path = os.path.join(output_dir, "best_model")
    early_stopping_patience = max(0, int(config.get("early_stopping_patience", 0)))
    early_stopping_min_delta = float(config.get("early_stopping_min_delta", 0.0))
    epochs_without_improve = 0
    global_step = 0
    history: List[Dict[str, float]] = []

    if early_stopping_patience > 0:
        logger.info(
            f"早停策略: patience={early_stopping_patience}, min_delta={early_stopping_min_delta:.2e}"
        )
    else:
        logger.info("早停策略: 关闭")

    for epoch in range(config["num_epochs"]):
        logger.info(f"\n{'=' * 50}")
        logger.info(f"Epoch {epoch + 1}/{config['num_epochs']}")
        logger.info(f"{'=' * 50}")

        train_loss, global_step = train_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            criterion,
            device,
            logger,
            config["logging_steps"],
            config["max_grad_norm"],
            gradient_accumulation_steps=gradient_accumulation_steps,
            use_fp16=use_fp16,
            use_bf16=use_bf16,
            scaler=scaler,
            writer=writer,
            global_step=global_step,
        )
        logger.info(f"训练损失: {train_loss:.4f}")

        valid_loss, valid_metrics, _ = evaluate(
            model,
            valid_loader,
            criterion,
            device,
            logger,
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

        for key in sorted(valid_metrics.keys()):
            if key.startswith("jsd_") and key.endswith("class"):
                logger.info(f"  {key}: {valid_metrics[key]:.4f}")

        current_valid_jsd = float(valid_metrics["jsd"])
        if current_valid_jsd > (best_jsd + early_stopping_min_delta):
            best_jsd = current_valid_jsd
            best_epoch = epoch + 1
            os.makedirs(best_model_path, exist_ok=True)

            torch.save(model.state_dict(), os.path.join(best_model_path, "pytorch_model.bin"))
            model.config.save_pretrained(best_model_path)
            tokenizer.save_pretrained(best_model_path)

            logger.info(f"保存最佳模型到: {best_model_path}")
            logger.info(f"最佳JSD: {best_jsd:.4f} (Epoch {best_epoch})")
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1
            logger.info(
                f"验证JSD未提升（当前连续{epochs_without_improve}个epoch）"
            )

        if early_stopping_patience > 0 and epochs_without_improve >= early_stopping_patience:
            logger.info(
                f"触发早停：连续 {epochs_without_improve} 个epoch未达到 min_delta={early_stopping_min_delta:.2e} 的提升"
            )
            break

        if (epoch + 1) % config.get("save_steps", 1) == 0:
            checkpoint_path = os.path.join(output_dir, f"checkpoint-epoch-{epoch + 1}")
            os.makedirs(checkpoint_path, exist_ok=True)
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_jsd": best_jsd,
                },
                os.path.join(checkpoint_path, "checkpoint.pt"),
            )
            logger.info(f"保存检查点到: {checkpoint_path}")

    logger.info("\n" + "=" * 50)
    logger.info("在测试集上评估...")
    logger.info("=" * 50)

    if best_epoch == 0:
        os.makedirs(best_model_path, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(best_model_path, "pytorch_model.bin"))
        model.config.save_pretrained(best_model_path)
        tokenizer.save_pretrained(best_model_path)
        if history:
            best_epoch = int(history[-1]["epoch"])
            best_jsd = float(history[-1]["valid_jsd"])
        logger.warning("训练过程中未检测到有效最佳轮次，已回退保存最后一轮模型作为 best_model")

    best_model_state_path = os.path.join(best_model_path, "pytorch_model.bin")
    model.load_state_dict(torch.load(best_model_state_path, map_location=device))
    logger.info(f"加载最佳模型: {best_model_state_path}")

    test_loss, test_metrics, test_examples = evaluate(
        model,
        test_loader,
        criterion,
        device,
        logger,
        print_examples=config["print_predict_examples"],
        use_fp16=use_fp16,
        use_bf16=use_bf16,
    )

    logger.info(f"测试损失: {test_loss:.4f}")
    logger.info(f"测试JSD: {test_metrics['jsd']:.4f} (±{test_metrics['jsd_std']:.4f})")
    logger.info(f"测试EMD: {test_metrics['emd']:.4f} (±{test_metrics['emd_std']:.4f})")
    logger.info("\n按类别数的JSD得分:")
    for key in sorted(test_metrics.keys()):
        if key.startswith("jsd_") and key.endswith("class"):
            logger.info(f"  {key}: {test_metrics[key]:.4f}")

    print_prediction_examples(test_examples, logger)

    results = {
        "best_epoch": best_epoch,
        "best_valid_jsd": float(best_jsd),
        "test_metrics": {k: float(v) for k, v in test_metrics.items()},
        "config": config,
    }

    results_path = os.path.join(output_dir, "results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    save_training_visualization(history, output_dir, logger)
    if writer is not None:
        writer.close()

    logger.info("\n训练完成！")
    logger.info(f"最佳验证JSD: {best_jsd:.4f} (Epoch {best_epoch})")
    logger.info(f"测试JSD: {test_metrics['jsd']:.4f}")
    logger.info(f"结果已保存至: {results_path}")
    logger.info(f"模型已保存至: {os.path.join(output_dir, 'best_model')}")


if __name__ == "__main__":
    main()