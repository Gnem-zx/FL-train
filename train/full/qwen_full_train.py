#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen 全参数训练脚本。

复用 full_train.py 的完整训练流程，默认读取 qwen_full.json，
并将损失函数限制为 kl_mse 与 jsd（可在配置文件里切换）。

使用方法:
1. python -m full.qwen_full_train --config qwen_full.json --u 1
2. python -m full.qwen_full_train --lr 1e-6 --loss jsd --u 1
"""

import os
import sys
from typing import Any, Dict, Tuple

try:
    from full import full_train as base_train
except ImportError:  # pragma: no cover
    import full_train as base_train

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(BASE_DIR, "qwen_full.json")
SUPPORTED_LOSSES = ["jsd", "kl_mse"]


def _inject_default_config(argv):
    if "--config" in argv:
        return argv
    return argv + ["--config", DEFAULT_CONFIG_PATH]


def _patch_base_resolve_config():
    origin_resolve_config = base_train.resolve_config

    def resolve_config_with_loss_guard(args) -> Tuple[Dict[str, Any], str, Dict[str, Any]]:
        config, config_path, cli_overrides = origin_resolve_config(args)
        loss_type = config.get("loss_type", "kl_mse")
        if loss_type not in SUPPORTED_LOSSES:
            raise ValueError(
                f"qwen_full_train.py 仅支持 loss_type in {SUPPORTED_LOSSES}，当前为: {loss_type}"
            )
        return config, config_path, cli_overrides

    base_train.resolve_config = resolve_config_with_loss_guard


def main():
    base_train.DEFAULT_CONFIG_PATH = DEFAULT_CONFIG_PATH
    base_train.SUPPORTED_LOSSES = SUPPORTED_LOSSES
    _patch_base_resolve_config()
    sys.argv = _inject_default_config(sys.argv)
    base_train.main()


if __name__ == "__main__":
    main()
