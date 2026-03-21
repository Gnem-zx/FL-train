# Base Baseline Evaluator

`base.py` 是一个独立的基线评估脚本，不依赖 `train/full` 或 `train/lora` 的训练/评估方法。

## 做了什么

- 加载 `AutoModelForMultipleChoice`
- 对同一题所有选项 **一次前向** 计算 logits（符合 `AutoModelForMultipleChoice` 原生用法）
- 对同一题所有选项 logits 做 softmax，得到预测分布
- 同时评估：
  - 细粒度（`options_dist`）
  - 粗粒度（`new_point` + `new_options_dist`）
- 指标：
  - `JSD` 相似度（越大越好）
  - `EMD`（越小越好）
  - `normalized_emd = emd / (num_options - 1)`（越小越好）
- 输出两个文件（均含 fine/coarse 两部分）：
  - `*_details.json`（逐样本）
  - `*_summary.json`（汇总）

## 快速运行

```bash
cd /home/dev/deberta/train
python -m base.base --max-samples 100
```

## 全量运行

```bash
cd /home/dev/deberta/train
python -m base.base

# 仅评估细粒度
python -m base.base --disable-coarse
```

## 常用参数

- `--model-path` 默认: `/models/deberta-v3-base`
- `--test-data-path` 默认: `/home/dev/deberta/data/checked/new-test.json`
- `--output-dir` 默认: `/home/dev/deberta/out/base`
- `--max-length` 默认: `320`
- `--max-samples` 默认: `0`（全量）
- `--device` 默认: `auto`（可传 `cpu` 或 `cuda:0`）
- `--disable-coarse` 默认: 关闭（加上该参数后只跑细粒度）

