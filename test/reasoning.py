# -*- coding: utf-8 -*-
"""
对你给的样本 JSON 做推理：
- 细粒度：预测 A~J 中哪个选项
"""

import json
import os 
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# =========================
# 1) 配置：模型路径 & 设备
# =========================
MODEL_PATH = "/home/gjg/mzx/model/deberta-v3-base"  # 你本地模型路径
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================
# 2) 组装输入文本的策略
# =========================
def build_input_text(sample: dict) -> str:
    """
    将你这种数据结构（instruction + input + options）拼成一个“单文本”输入。
    为什么这么做？
    - 很多分类微调会把「指令/问题/选项」拼到一起，然后让模型输出类别（A~J）
    - 这种方式对任意 encoder 分类模型都兼容（不依赖 text_pair）
    """
    instruction = sample.get("instruction", "").strip()
    question = sample.get("input", "").strip()

    # options 是一个列表：["(A)xxx", "(B)xxx", ...]
    options_list = sample.get("options", [])
    options_text = "\n".join(options_list).strip()

    # 你也可以根据自己训练时的输入格式调整这里的拼接模板；
    # “推理时必须尽量和训练时一致”，否则效果会掉很多
    text = (
        f"{instruction}\n"
        f"{question}\n"
        f"{options_text}\n"
    )
    return text


# =========================
# 3) 标签处理：细粒度 A~J
# =========================
def get_id2label_and_label_list(model, sample: dict):
    """
    从模型 config 里拿 id2label。
    但有些模型 config 里可能是默认的 LABEL_0/LABEL_1 或者缺失，
    所以这里做一个兜底：强制按 A~J 构造 label_list。
    """
    # 你给的 options: "(A)Being effective", "(B)2", ... "(J)Being democratic"
    # 我们希望 label_list = ["A","B","C","D","E","F","G","H","I","J"]（顺序很关键！）
    default_label_list = [chr(ord("A") + i) for i in range(10)]

    # 1) 先尝试从模型里读
    id2label = getattr(model.config, "id2label", None)

    # 2) 判断 id2label 是否可用：必须是 dict，且覆盖 0..num_labels-1
    num_labels = int(getattr(model.config, "num_labels", 0) or 0)

    usable = False
    if isinstance(id2label, dict) and num_labels > 0:
        # config 里的 key 可能是 int 或 str，这里统一转 int 做检查
        keys = set()
        for k in id2label.keys():
            try:
                keys.add(int(k))
            except Exception:
                pass
        if all(i in keys for i in range(num_labels)):
            usable = True

    if usable:
        # 把 id2label 规范化成：int -> str
        norm_id2label = {int(k): str(v) for k, v in id2label.items()}
        # 同时构造一个按 id 顺序排列的 label_list
        label_list = [norm_id2label[i] for i in range(num_labels)]
        return norm_id2label, label_list

    # 3) 兜底：按 A~J 构造
    # 注意：这要求你的模型分类头确实是 10 类并且训练时对应 A~J 的顺序
    # 否则你需要把训练时的 label 顺序写在这里
    norm_id2label = {i: default_label_list[i] for i in range(len(default_label_list))}
    label_list = default_label_list
    return norm_id2label, label_list


# =========================
# 5) 单样本推理函数
# =========================
@torch.no_grad()
def infer_one(sample: dict, tokenizer, model) -> dict:
    """
    对单条样本做推理，返回结构化结果：
    - fine_pred：A~J 预测标签
    - fine_probs：A~J 概率分布
    - coarse_pred：第一/二/三类预测
    - coarse_probs：三类概率分布（由细粒度聚合而来）
    """
    # 1) 拼接输入文本
    text = build_input_text(sample)

    # 2) tokenizer 编码
    # return_tensors="pt"：输出 PyTorch Tensor
    # truncation=True：超长自动截断（防止超过模型最大长度报错）
    # padding=True：这里单条也可以不 pad，但为了后续批处理一致，写上也无妨
    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    # 3) 把张量挪到 GPU/CPU
    enc = {k: v.to(DEVICE) for k, v in enc.items()}

    # 4) 前向推理得到 logits
    out = model(**enc)
    logits = out.logits  # [batch=1, num_labels]

    # 5) softmax 得到概率
    probs = torch.softmax(logits, dim=-1).squeeze(0)  # [num_labels]

    # 6) 获取 id2label / label_list（用于解析输出）
    id2label, label_list = get_id2label_and_label_list(model, sample)

    # 7) 构造 A~J 概率字典
    #    注意：label_list 的顺序必须和 probs 的类别维度一致
    fine_probs = {}
    for i in range(len(label_list)):
        fine_probs[label_list[i]] = float(probs[i].item())

    # 8) 细粒度预测标签（取概率最大者）
    pred_idx = int(torch.argmax(probs).item())
    fine_pred = label_list[pred_idx]

    return {
        "id": sample.get("id"),
        "fine_pred": fine_pred,
        "fine_probs": fine_probs,      # A~J 概率
        "input_text_preview": text[:200]  # 可选：方便你排查输入拼接是否符合预期
    }


def main():
    # =========================
    # 6) 加载 tokenizer / model
    # =========================
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(DEVICE)
    model.eval()

    # =========================
    # 7) 你的样本（示例）
    # =========================
    sample = {
        "id": "201",
        "instruction": "How would someone from Andorra answer the following question:\n\n",
        "input": "People learn what is going on in this country and the world from various sources. For each of the following sources, please indicate whether you use it to obtain information daily, weekly, monthly, less than monthly or never: Daily newspaper \nHere are the options: \n",
        "options": [
            "(A)Daily",
            "(B)Weekly",
            "(C)Monthly",
            "(D)Less than monthly",
            "(E)Never"
        ]
        # "options_dist": {
        # "B": 24.7,
        # "A": 56.99999999999999,
        # "E": 10.0,
        # "D": 2.9000000000000004,
        # "C": 5.4
        # },
    }

    # =========================
    # 8) 执行推理并打印结果
    # =========================
    result = infer_one(sample, tokenizer, model)

    # 你可以按需要格式化输出
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "2"
    main()
