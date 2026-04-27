# Full 训练脚本说明（full_train.py）

本文档说明 full_train.py 的用途、运行方式、训练流程、输出文件，以及 full.json 中各项配置的实际含义。

## 1. 脚本用途

该脚本执行全参数训练，用于预测粗粒度类别的概率分布。

- 输入：instruction + input，与每个粗粒度类别对应的一组候选选项文本
- 标签：new_options_dist，对应粗粒度类别分布
- 输出：长度为当前样本类别数的概率分布

当前模型不是单标签分类，而是分布预测任务。脚本会计算预测分布与目标分布之间的损失，并在验证集上使用 JSD、EMD 等指标评估。

---

## 2. 运行方式

在 full 目录下执行：

```bash
python full_train.py --config full.json --u 1
```

或者直接覆盖学习率：

```bash
python full_train.py --lr 1e-6 --u 1
```

说明：

- --config：指定配置文件路径，默认读取当前目录下的 full.json。
- --lr：直接覆盖配置文件中的 learning_rate，与 --config 二选一。
- --u：指定 GPU 编号，脚本内部会映射到 cuda:u。

### 2.1 可视化 loss（推荐）

训练期间脚本会自动写入 TensorBoard 日志到本次实验目录下的 `tb/`，并在训练结束后额外输出：

- `history.json`：每个 epoch 的 train/valid loss、JSD、EMD
- `loss_curve.png`：train_loss 与 valid_loss 的静态曲线图（需安装 matplotlib）

启动 TensorBoard：

```bash
tensorboard --logdir /home/dev/deberta/out/full
```

然后在浏览器打开命令行打印的地址（默认通常是 `http://localhost:6006`）。

---

## 3. 训练流程

脚本按以下顺序执行。

### 3.1 读取配置并创建输出目录

脚本先解析命令行参数，再读取配置文件，并创建如下输出目录：

```text
{output_dir}/full_train_YYYYMMDD_HHMMSS/
```

同时会把当前配置保存一份到本次实验目录中的 config.json，方便复现。

### 3.2 设置日志、随机种子和设备

- 日志同时输出到终端和日志文件
- 使用 seed 固定 Python、NumPy、PyTorch 的随机性
- 根据 --u 选择运行设备；如果机器没有 CUDA，则退回 CPU

### 3.3 加载并过滤数据

脚本会依次加载：

- train_data_path
- valid_data_path
- test_data_path

然后过滤缺失关键字段的样本。当前要求样本必须包含以下字段：

- instruction
- input
- options
- new_point
- new_options_dist

如果样本缺失这些字段，或者 new_point / new_options_dist 为空，就会被丢弃并写入日志。

### 3.4 数据处理

数据集类是 CoarseGrainedDataset，主要做以下工作：

1. 把 question 构造成 instruction 与 input 的拼接文本。
2. 根据 new_point 中的粗粒度类别，把原始 options 重新组织成“类别 -> 对应选项文本”的形式。
3. 将每个粗粒度类别转换成一个 choice 文本，例如：

```text
Class 1: (A) ... (C) ...
Class 2: (B) ... (D) ...
```

4. 按 new_point 的类别顺序，从 new_options_dist 中提取目标分布，并归一化。

这里有一个重要点：标签顺序是按 new_point 中类别出现顺序对齐的，而不是直接依赖 new_options_dist 的键顺序。

### 3.5 分词器

脚本使用：

- DebertaV2Tokenizer.from_pretrained(model_name, use_fast=False, fix_mistral_regex=True)

输入给 tokenizer 的不是单句，而是成对文本：

- 第一段：question_text
- 第二段：choice_text

collator 会把一个 batch 展平为多个 question-choice 对，再统一分词和动态 padding，最终整理成形状为：

```text
[batch_size, num_choices, seq_len]
```

这正是 Multiple Choice 模型头所需的输入形式。

### 3.6 选择模型头

脚本中的模型类是 DistributionPredictionModel，其内部加载：

- AutoModelForMultipleChoice.from_pretrained(model_name)

这意味着底层 backbone 仍然是 DeBERTa，但输出头采用 Hugging Face 的多选题结构。模型先为每个粗粒度类别生成一个 logits，再经过 mask 和 softmax，得到概率分布。

之所以使用 Multiple Choice 结构，是因为每个样本本质上是在若干个粗粒度候选类别之间分配概率。

### 3.7 设置优化器

当前优化器固定为：

- AdamW

使用的关键参数：

- learning_rate
- weight_decay

优化器作用于全部可训练参数，也就是全参数训练，不是 LoRA 微调。

### 3.8 学习率调度器

当前学习率调度器固定为：

- get_linear_schedule_with_warmup

总训练步数计算方式为：

$$
	ext{total\_steps} = \lceil \frac{\text{len(train\_loader)}}{\text{gradient\_accumulation\_steps}} \rceil \times \text{num\_epochs}
$$

预热步数为：

$$
	ext{warmup\_steps} = \lfloor \text{total\_steps} \times \text{warmup\_ratio} \rfloor
$$

也就是说，warmup_ratio 不是按 epoch 算，而是按总优化步数占比来算。

### 3.9 损失函数

脚本通过以下配置选择损失函数：

- loss_type = cross_entropy
- loss_type = jsd
- loss_type = kl_mse

当前 full.json 中设置的是：

- cross_entropy

不同损失的含义：

- cross_entropy：用目标分布监督预测分布，适合当前这种分布拟合场景。
- jsd：直接优化分布之间的 Jensen-Shannon 一致性。
- kl_mse：同时考虑 KL 散度和均方误差。

### 3.10 训练循环

每个 epoch 中，训练逻辑如下：

1. 从 DataLoader 取出一个 batch。
2. 将 input_ids、attention_mask、choice_mask、labels 移到设备上。
3. 前向传播，得到每个粗粒度类别的预测概率。
4. 根据 loss_type 计算损失。
5. 如果开启了 gradient_accumulation_steps，则先对 loss 做等比例缩放。
6. 反向传播计算梯度。
7. 执行梯度裁剪，阈值由 max_grad_norm 控制。
8. 调用 optimizer.step() 和 scheduler.step()。
9. 定期打印平均 loss、学习率、序列长度和显存峰值。

mixed_precision 可显式设置为 none、fp16、bf16：

- fp16：启用 float16 autocast 与 GradScaler。
- bf16：启用 bfloat16 autocast，不使用 GradScaler。
- none：关闭混合精度。

如果 gradient_checkpointing 为 true，则会启用梯度检查点，以减少显存占用，但会增加一定计算开销。

### 3.11 验证与测试

每个 epoch 结束后，脚本都会在验证集上评估：

- 验证损失
- JSD
- EMD
- 按类别数分组的 JSD

训练结束后，会重新加载 best_model/pytorch_model.bin，并在测试集上评估一次，最后将结果写入 results.json。

---

## 4. 保存模型

### 4.1 最优模型

当验证集 JSD 优于历史最佳时，会保存到：

```text
best_model/
```

其中包括：

- pytorch_model.bin：模型权重
- config.json：模型配置
- tokenizer_config.json、spm.model 等 tokenizer 文件

这里保存的是 PyTorch 权重和 tokenizer，不会额外保存 TensorFlow 或 Rust 格式权重。

### 4.2 检查点

脚本还会按条件保存 checkpoint，内容包括：

- 当前 epoch
- model_state_dict
- optimizer_state_dict
- scheduler_state_dict
- best_jsd

检查点路径类似：

```text
checkpoint-epoch-10/checkpoint.pt
```

---

## 5. 当前 full.json 配置示例

```json
{
  "model_name": "/models/deberta-v3-base",
  "train_data_path": "/home/dev/deberta/data/checked/new-train.json",
  "valid_data_path": "/home/dev/deberta/data/checked/new-valid.json",
  "test_data_path": "/home/dev/deberta/data/checked/new-test.json",
  "output_dir": "./cross_entropy_model",

  "loss_type": "cross_entropy",
  "learning_rate": 1e-6,
  "num_epochs": 10,
  "warmup_ratio": 0.12,
  "weight_decay": 0.05,
  "max_grad_norm": 0.8,
  "batch_size": 8,
  "max_length": 300,
  "seed": 42,

  "gradient_accumulation_steps": 1,

  "num_classes": 3,
  "print_train_examples": 3,
  "print_predict_examples": 3,

  "logging_steps": 50,
  "eval_steps": 100,
  "save_steps": 100,
  "save_total_limit": 3,

  "mixed_precision": "fp16",
  "gradient_checkpointing": true,
  "dataloader_num_workers": 4
}
```

---

## 6. 配置项说明

### 6.1 模型与路径

- model_name：预训练模型路径或 Hugging Face 模型名。当前指向本地目录 /models/deberta-v3-base。
- train_data_path：训练集路径。
- valid_data_path：验证集路径。
- test_data_path：测试集路径。
- output_dir：本次实验输出根目录。脚本会在该目录下再自动创建带时间戳的子目录。

### 6.2 训练超参数

- loss_type：损失函数类型，可选 cross_entropy、jsd、kl_mse。
- learning_rate：AdamW 学习率。
- num_epochs：训练轮数。
- warmup_ratio：线性 warmup 占总训练步数的比例。
- weight_decay：权重衰减，抑制过拟合。
- max_grad_norm：梯度裁剪阈值，用于防止梯度爆炸。
- batch_size：DataLoader 的 batch 大小。
- max_length：question-choice 编码后的最大序列长度，超长内容会被截断。
- seed：随机种子，影响参数初始化、数据顺序和部分底层计算。

### 6.3 训练稳定性与显存相关

- gradient_accumulation_steps：梯度累计步数。大于 1 时，可用更小显存模拟更大有效 batch。
- mixed_precision：显式设置混合精度模式，可选 none、fp16、bf16。仅在 CUDA 环境下生效。
- gradient_checkpointing：是否启用梯度检查点，用显存换算力。
- dataloader_num_workers：DataLoader 的 worker 数量。数值过大可能增加 CPU 压力或启动开销。

### 6.4 数据与标签相关

- num_classes：兼容字段。当前脚本会按每个样本的实际类别数动态处理，这个值不会强制把所有样本固定成同样类别数，但仍会传给部分组件以保持接口兼容。
- print_train_examples：训练开始前打印的训练样例数量。
- print_predict_examples：测试完成后打印的预测样例数量。

### 6.5 日志、评估与保存

- logging_steps：训练阶段每隔多少个 step 打印一次日志。
- eval_steps：当前脚本中未实际使用。现在验证是在每个 epoch 结束后执行，而不是按 step 执行。
- save_steps：字段名是按 step 命名，但当前代码实际上按 epoch 判断是否保存 checkpoint。也就是说，只有当 (epoch + 1) % save_steps == 0 时才会保存。
- save_total_limit：当前脚本中未实际使用，不会自动清理旧 checkpoint。

---

## 7. 输出文件结构

每次运行会生成一个新的实验目录，例如：

```text
cross_entropy_model/
└── full_train_20260311_123456/
    ├── config.json
    ├── training_log_*.log
    ├── results.json
    ├── best_model/
    │   ├── pytorch_model.bin
    │   ├── config.json
    │   ├── tokenizer_config.json
    │   ├── special_tokens_map.json
    │   └── spm.model
    └── checkpoint-epoch-*/
        └── checkpoint.pt
```

其中：

- config.json：本次训练实际使用的配置快照。
- training_log_*.log：训练日志。
- results.json：最终测试结果和最佳验证结果。
- best_model：验证集表现最优时保存的模型。
- checkpoint-epoch-*：周期性保存的训练状态。

---

## 8. 指标说明

- JSD：脚本里实际记录的是 1 - Jensen-Shannon distance，通常越大越好。
- EMD：Earth Mover's Distance，也就是 Wasserstein 距离，通常越小越好。
- jsd_3class、jsd_4class 等：表示按类别数分组后的 JSD，便于观察不同类别数量样本上的表现差异。

---

## 9. 使用建议

1. model_name 应指向能被 from_pretrained 正常读取的模型目录。
2. 如果显存不足，优先尝试减小 batch_size、max_length，或者增大 gradient_accumulation_steps。
3. 如果训练较慢但显存有余量，可以关闭 gradient_checkpointing。
4. 当前 eval_steps 和 save_total_limit 没有实际生效，如果后续希望按 step 验证和限制 checkpoint 数量，需要修改代码实现。
5. 如果只想快速试学习率，可以使用 --lr 直接覆盖 full.json 中的 learning_rate，而无需改配置文件。