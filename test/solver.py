# -*- coding: utf-8 -*-
"""
DeBERTa-v3-base 基准推理 + 分布评估脚本
- 输入：JSON / JSONL，元素结构类似你给的示例（含 options、options_dist、new_point、new_options_dist）
- 输出：每条样本的预测分布、JSD/EMD 以及整体汇总指标

推理方法（零样本 baseline）：
- 使用 DeBERTa-v3-base 的 MaskedLM 头
- 对每个候选选项，拼接成一句文本：instruction + input + option_text
- 计算 pseudo log-likelihood（逐 token mask 的对数似然和）
- 对所有选项得分做 softmax => 得到预测概率分布

评估：
- 细粒度：pred_options_prob vs gold_options_prob（由 options_dist 归一化）
- 指标：
  * JSD：越大越好（1 表示完全一致）
  * EMD：越小越好（把类别当作一维有序轴时的分布搬运距离）
"""

import argparse
import json
import math
import os
import re
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM
from tqdm import tqdm

from scipy.spatial import distance
from scipy.stats import wasserstein_distance


# -----------------------------
# 通用工具函数
# -----------------------------

def read_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    """读取 JSON list 或 JSONL（每行一个 JSON object）。"""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        return []

    # 简单判断：如果第一非空字符是 '['，当作 JSON list
    if text.lstrip().startswith("["):
        return json.loads(text)

    # 否则当作 JSONL
    items = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        items.append(json.loads(line))
    return items


def write_json(path: str, obj: Any):
    """写 JSON（带缩进，便于检查）。"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def softmax(x: np.ndarray) -> np.ndarray:
    """数值稳定 softmax。"""
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / (np.sum(ex) + 1e-12)


def normalize_dist(d: Dict[str, float], keys_in_order: List[str]) -> np.ndarray:
    """
    将 dict 分布按 keys_in_order 取出并归一化成概率数组。
    - 若某 key 不存在，按 0 处理
    """
    arr = np.array([float(d.get(k, 0.0)) for k in keys_in_order], dtype=np.float64)
    s = arr.sum()
    if s <= 0:
        # 极端情况：全 0，则平均分布（避免 NaN）
        return np.ones_like(arr) / max(len(arr), 1)
    return arr / s


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    """
    计算 JSD（Jensen-Shannon Divergence），范围 [0, 1]（以 log base=2 时）
    这里返回 1 - JSD，使得数值越大越好（1 表示完全一致，0 表示完全不一致）。
    """
    return 1.0 - float(distance.jensenshannon(p, q))


def emd_1d(p: np.ndarray, q: np.ndarray) -> float:
    """
    计算一维 EMD（Wasserstein distance）。
    这里把类别当作 0..n-1 的有序点位，因此只适合“选项存在自然顺序”的情况。
    - 对你这类满意度(1..10)或频率(A..D)通常是有序的，EMD 很合适。
    """
    return float(wasserstein_distance( p, q))


def parse_option_key(option_str: str) -> str:
    """
    从 "(A)xxx" / "(J)Satisfied" 这种字符串里解析出 key，例如 "A" / "J"。
    """
    m = re.match(r"^\(\s*([A-Za-z])\s*\)", option_str.strip())
    if not m:
        # 若不符合，退化为整个字符串（避免崩）
        return option_str.strip()
    return m.group(1).upper()


def build_prompt(instruction: str, input_text: str, option_text: str) -> str:
    """
    拼接推理输入文本。你可以按需要调整模板。
    """
    # 这里尽量保持你原始数据字段语义：
    # instruction: "How would someone from Colombia answer the following question:\n\n"
    # input: 问题主体 + "Here are the options: \n"
    # option_text: "(A)Dissatisfied" 等
    return f"{instruction}{input_text}{option_text}"


# -----------------------------
# MaskedLM pseudo log-likelihood 打分
# -----------------------------

@torch.no_grad()
def pseudo_log_likelihood_score(
    model: AutoModelForMaskedLM,
    tokenizer: AutoTokenizer,
    text: str,
    device: torch.device,
    max_length: int = 256,
    fast_loss: bool = False,
    mask_special_tokens: bool = False,
) -> float:
    """
    用 MaskedLM 计算 pseudo log-likelihood：
    - 对输入 token（通常不包含 special tokens）逐个位置 mask
    - 取模型对该真实 token 的 log prob
    - 累加得到总分（越大越好）

    说明：
    - 这是一种常见的“MLM 句子打分”方法，用于给候选答案排序/归一化成概率分布。
    - 复杂度 ~ O(L) 次前向；L 越长越慢，所以建议 max_length 不要太大。
    """
    # 编码
    enc = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
        add_special_tokens=True,
    )
    input_ids = enc["input_ids"].to(device)          # shape: [1, seq_len]
    attention_mask = enc["attention_mask"].to(device)

    # 快速模式：一次前向用 labels 直接得到平均负对数似然，忽略 special 与 padding
    if fast_loss:
        labels = input_ids.clone()
        special_ids = set(tokenizer.all_special_ids)
        for sid in special_ids:
            labels[input_ids == sid] = -100
        labels[attention_mask == 0] = -100
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = float(outputs.loss.item())
        return -loss

    # 精确 PLL：逐 token mask（较慢）
    special_ids = set(tokenizer.all_special_ids)
    seq_len = input_ids.size(1)

    total_logp = 0.0
    count = 0

    for i in range(seq_len):
        token_id = int(input_ids[0, i].item())

        if (not mask_special_tokens) and (token_id in special_ids):
            continue

        masked_input = input_ids.clone()
        masked_input[0, i] = tokenizer.mask_token_id

        outputs = model(input_ids=masked_input, attention_mask=attention_mask)
        logits = outputs.logits  # [1, seq_len, vocab]

        log_probs = torch.log_softmax(logits[0, i], dim=-1)
        total_logp += float(log_probs[token_id].item())
        count += 1

    if count == 0:
        return -1e9

    avg_logp = total_logp / count
    return avg_logp


def predict_option_distribution(
    model: AutoModelForMaskedLM,
    tokenizer: AutoTokenizer,
    instruction: str,
    input_text: str,
    options: List[str],
    device: torch.device,
    max_length: int = 256,
    fast_loss: bool = False,
) -> Tuple[List[str], np.ndarray]:
    """
    对一条样本的多个候选 option 计算概率分布：
    - 返回 option_keys（如 ["A","B",...]) 与对应预测概率数组（同序）
    """
    option_keys = [parse_option_key(o) for o in options]
    scores = []

    for opt in options:
        text = build_prompt(instruction, input_text, opt)
        s = pseudo_log_likelihood_score(
            model=model,
            tokenizer=tokenizer,
            text=text,
            device=device,
            max_length=max_length,
            fast_loss=fast_loss,
        )
        scores.append(s)

    scores = np.array(scores, dtype=np.float64)
    probs = softmax(scores)
    return option_keys, probs


def debug_single_sample(
    item: Dict[str, Any],
    model: AutoModelForMaskedLM,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int = 256,
    fast_loss: bool = True,
):
    """对单条样本进行推理并打印输入 prompt、得分和归一化概率。"""
    instruction = item.get("instruction", "")
    input_text = item.get("input", "")
    options = item.get("options", [])

    option_keys = [parse_option_key(o) for o in options]
    scores = []

    print("==== Single Sample Debug ====")
    print(f"id: {item.get('id', '')}")

    for opt, key in zip(options, option_keys):
        prompt = build_prompt(instruction, input_text, opt)
        score = pseudo_log_likelihood_score(
            model=model,
            tokenizer=tokenizer,
            text=prompt,
            device=device,
            max_length=max_length,
            fast_loss=fast_loss,
        )
        scores.append(score)

        print(f"\n--- Option {key} ---")
        print(prompt)
        print(f"score: {score:.6f}")

    scores_arr = np.array(scores, dtype=np.float64)
    probs = softmax(scores_arr)

    print("\n--- Normalized probabilities ---")
    for key, p in zip(option_keys, probs):
        print(f"{key}: {p:.6f}")

    return option_keys, probs


# -----------------------------
# 主流程：推理 + 评估 + 汇总
# -----------------------------

def main():

    input = "/home/gjg/mzx/lora-deberta/data/wvs_test_p.json"
    output = "lora_solver_kl_mse_model.json"
    model_name = "/home/gjg/mzx/model/deberta-v3-base"

    max_length = 900
    device = "cuda"
    fast_loss = True  # True: 单次前向近似，速度快；False: 逐 token PLL，精度高但慢
    debug_id = 201  # 若设置为样本 id（字符串），只对该样本做单条推理并打印
    debug_index = None  # 若设置为整数，下标取样本（优先使用 debug_id）

    # 设备选择
    if device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    # 加载模型与分词器
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, fix_mistral_regex=True)
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    model.to(device)
    model.eval()

    data = read_json_or_jsonl(input)

    # 单样本调试模式：打印 prompt、得分和概率后退出
    if debug_id is not None or debug_index is not None:
        target = None
        if debug_id is not None:
            for it in data:
                if str(it.get("id", "")) == str(debug_id):
                    target = it
                    break
        elif debug_index is not None and 0 <= debug_index < len(data):
            target = data[debug_index]

        if target is None:
            print("Debug sample not found.")
            return

        debug_single_sample(
            item=target,
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_length=max_length,
            fast_loss=fast_loss,
        )
        return

    results = []
    fine_jsd_list, fine_emd_list = [], []

    for item in tqdm(data, desc="Inference", ncols=100):
        _id = str(item.get("id", ""))
        instruction = item.get("instruction", "")
        input_text = item.get("input", "")
        options = item.get("options", [])

        # 1) 预测细粒度分布
        option_keys, pred_probs = predict_option_distribution(
            model=model,
            tokenizer=tokenizer,
            instruction=instruction,
            input_text=input_text,
            options=options,
            device=device,
            max_length=max_length,
            fast_loss=fast_loss,
        )

        # 2) 构造细粒度 gold 分布（options_dist）
        gold_options_dist = item.get("options_dist", {})
        gold_probs = normalize_dist(gold_options_dist, option_keys)

        # 3) 计算细粒度指标
        fine_jsd_val = jsd(pred_probs, gold_probs)
        fine_emd_val = emd_1d(pred_probs, gold_probs)

        fine_jsd_list.append(fine_jsd_val)
        fine_emd_list.append(fine_emd_val)

        # 4) 保存单条结果（便于你做误差分析）
        one = {
            "id": _id,
            "option_order": option_keys,  # 如 ["J","I",...,"A"]（与你 options 顺序一致）
            "pred_probs": {k: float(v) for k, v in zip(option_keys, pred_probs)},
            "gold_probs": {k: float(v) for k, v in zip(option_keys, gold_probs)},
            "fine_jsd": float(fine_jsd_val),
            "fine_emd": float(fine_emd_val),
        }
        results.append(one)

    # 5) 汇总统计（仅细粒度）
    summary = {
        "model": model_name,
        "device": str(device),
        "num_samples": len(results),

        "fine": {
            "mean_jsd": float(np.mean(fine_jsd_list)) if fine_jsd_list else None, 
            "mean_emd": float(np.mean(fine_emd_list)) if fine_emd_list else None,
            "median_jsd": float(np.median(fine_jsd_list)) if fine_jsd_list else None, 
            "median_emd": float(np.median(fine_emd_list)) if fine_emd_list else None,
        },
    }

    out = {
        "summary": summary,
        "results": results,
    }
    write_json(output, out)

    print("Done.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    main()
