#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen LoRA 训练脚本。

复用 lora_train.py 的完整训练流程，默认读取 qwen_lora.json，
并将损失函数限制为 kl_mse 与 jsd（可在配置文件里切换）。

使用方法:
1. python -m lora.qwen_lora_train --u 1
2. python -m lora.qwen_lora_train --config qwen_lora.json --loss jsd --u 1
"""

import os
import sys
from typing import Any, Dict, Tuple

try:
    from lora import lora_train as base_train
except ImportError:  # pragma: no cover
    import lora_train as base_train

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(BASE_DIR, "qwen_lora.json")
SUPPORTED_LOSSES = ["jsd", "kl_mse"]


def _inject_default_config(argv):
    if "--config" in argv:
        return argv
    return argv + ["--config", DEFAULT_CONFIG_PATH]


def _patch_base_resolve_config():
    origin_resolve_config = base_train.resolve_config

    def resolve_config_with_qwen_guards(args) -> Tuple[Dict[str, Any], str]:
        config, config_path = origin_resolve_config(args)

        loss_type = config.get("loss_type", "kl_mse")
        if loss_type not in SUPPORTED_LOSSES:
            raise ValueError(
                f"qwen_lora_train.py 仅支持 loss_type in {SUPPORTED_LOSSES}，当前为: {loss_type}"
            )

        base_model_path = str(config.get("base_model_path", "")).strip()
        if not base_model_path:
            raise ValueError("qwen_lora_train.py 要求 base_model_path 指向全参训练后的 best_model 目录")

        full_weight_path = os.path.join(base_model_path, "pytorch_model.bin")
        if not os.path.exists(full_weight_path):
            raise FileNotFoundError(
                f"未找到全参模型权重: {full_weight_path}。请将 base_model_path 指向 full 训练产物中的 best_model 目录。"
            )

        return config, config_path

    base_train.resolve_config = resolve_config_with_qwen_guards


def main():
    base_train.DEFAULT_CONFIG_PATH = DEFAULT_CONFIG_PATH
    base_train.SUPPORTED_LOSSES = SUPPORTED_LOSSES
    _patch_base_resolve_config()
    sys.argv = _inject_default_config(sys.argv)
    base_train.main()


if __name__ == "__main__":
    main()
