# LoRA 训练脚本说明（lora_train.py）

本文档说明 lora_train.py 的用途、运行方式、训练流程、输出文件，以及 lora.json 中各项配置的实际含义。

## 1. 脚本用途

该脚本执行 LoRA 微调，用于在全参数训练后的 DeBERTa 编码器基础上，继续预测细粒度选项概率分布。

- 输入：instruction + input 组成的问题文本，与 options 拼接成的选项文本
- 标签：options_dist，对应细粒度选项分布
- 输出：长度为当前样本选项数的概率分布

当前任务不是单标签分类，而是分布预测任务。脚本会在加载全参数训练得到的 encoder 权重后，只训练 LoRA 参数和新初始化的分类头，并在验证集上使用 JSD、EMD 等指标评估。

---

## 2. 运行方式

在 lora 目录下执行：

```bash
python lora_train.py --config lora.json
```

如果要指定 GPU，可在命令前设置环境变量：

```bash
CUDA_VISIBLE_DEVICES=4 python lora_train.py --config lora.json
```

说明：

- --config：指定配置文件路径；如果不传，默认读取当前脚本同目录下的 lora.json。
- CUDA_VISIBLE_DEVICES：由外部控制使用哪张 GPU，脚本内部会自动选择 cuda 或 cpu。

### 2.1 可视化 loss（推荐）

训练期间脚本会按配置写入 TensorBoard 日志，并在训练结束后输出训练历史文件：

- `tb_enable`：是否启用 TensorBoard 实时日志（默认 `true`）
- `tb_log_subdir`：TensorBoard 日志子目录（默认 `tb`）
- `plot_after_train`：是否在训练后保存 `loss_curve.png`（默认 `true`，需安装 matplotlib）

本次实验目录（`lora_train_时间戳`）中会生成：

- `tb/`：TensorBoard 标量日志（step/epoch loss、lr、valid 指标）
- `history.json`：每个 epoch 的 `train_loss`、`valid_loss`、`valid_jsd`、`valid_emd`
- `loss_curve.png`：训练/验证 loss 静态图

启动 TensorBoard：

```bash
tensorboard --logdir /home/dev/deberta/out/lora
```

---

## 3. 代码结构

当前 LoRA 训练逻辑已按模块拆分，lora_train.py 只保留训练主流程。

- lora_train.py：训练、验证、测试主流程，以及优化器、调度器和模型保存逻辑。
- dataset.py：FineGrainedDataset 与 FineGrainedCollator，负责数据集读取、标签构造和动态 padding。
- model.py：FineGrainedDistributionModel、LoRA 注入、损失函数和评估指标。
- utils.py：日志、随机种子、配置读取、数据过滤、全参 checkpoint 权重加载，以及示例打印。

这种结构的目的是让模型结构、数据处理和训练流程解耦，后续修改分类头、loss 或 collator 时，不需要再在主脚本里翻大段代码。

---

## 4. 训练流程

脚本按以下顺序执行。

### 4.1 读取配置并创建输出目录

脚本先解析命令行参数，再读取配置文件，并创建如下输出目录：

```text
{output_dir}/lora_train_YYYYMMDD_HHMMSS/
```

同时会把当前配置保存一份到本次实验目录中的 config.json，方便复现。

### 4.2 设置日志、随机种子和设备

- 日志同时输出到终端和日志文件。
- 使用 seed 固定 Python、NumPy、PyTorch 的随机性。
- 如果检测到 CUDA，则使用 GPU；否则退回 CPU。

### 4.3 加载并过滤数据

脚本会依次加载：

- train_data_path
- valid_data_path
- test_data_path

然后过滤无效样本。当前要求样本至少满足：

- 包含 options
- 包含 options_dist
- options 非空
- options_dist 非空
- options_dist 的权重和大于 0

如果样本不满足这些条件，会被丢弃并写入日志。

### 4.4 数据处理

数据集类是 FineGrainedDataset，主要做以下工作：

1. 将问题文本构造成 instruction 与 input 的拼接结果。
2. 将原始 options 拼接成一个选项文本字符串。
3. 把 options_dist 映射为固定长度向量，索引顺序按 A、B、C、D 等字母顺序对齐。
4. 如果标签分布存在数值异常，会先做清洗；如果有效权重和不大于 0，则回退成当前有效选项上的均匀分布。

这里有一个重要点：标签分布并不是直接依赖 JSON 中键的顺序，而是按选项字母映射到固定索引位置。

### 4.5 分词器与动态 padding

脚本使用：

- AutoTokenizer.from_pretrained(base_model_path, use_fast=False, fix_mistral_regex=True)

输入给 tokenizer 的不是单句，而是成对文本：

- 第一段：question_text
- 第二段：options_text

FineGrainedCollator 会在 batch 级别统一分词和动态 padding，而不是在单样本阶段固定 pad 到 max_length。这样每个 batch 的实际序列长度只会扩展到当前 batch 中最长样本，大幅减少无效计算和显存占用。

这也是当前 LoRA 训练相比旧版本最重要的效率优化之一。

### 4.6 模型结构

脚本中的模型类是 FineGrainedDistributionModel，其内部结构是：

1. 先根据 base_model_path 读取 DeBERTa 配置。
2. 使用配置构建 encoder 结构。
3. 从全参数训练保存的 checkpoint 中只加载 encoder.* 权重。
4. 在 encoder 上注入 LoRA adapter。
5. 使用新的分布预测分类头输出选项 logits。

当前分类头不是原来的 768 -> 768 -> 输出，而是：

```text
LayerNorm -> Dropout -> Linear(hidden_size, 256) -> GELU -> Dropout -> Linear(256, max_num_options)
```

这样做的目的有两个：

- 降低分类头参数量，减少过拟合风险。
- 保留非线性表达能力，不把预测头压得过于简单。

### 4.7 可学习温度

模型中 temperature 不再是固定超参数，而是一个有上下界的可学习标量。

具体做法是：

- 实际训练参数是 temperature_logit。
- 通过 sigmoid 映射到 [temperature_min, temperature_max] 区间。

这样模型可以在训练中自动调整输出分布的锐度，同时不会因为温度无限增大或无限接近 0 而导致训练数值发散。

当前代码还增加了温度稳定逻辑：

- 如果检测到 temperature_logit 非有限，会恢复到初始值。
- 每次参数更新后都会把 temperature_logit 裁剪在安全范围内。

### 4.8 优化器

当前优化器固定为：

- AdamW

但和 full 训练不同，LoRA 训练把参数拆成两个组：

1. LoRA 参数组。
2. 分类头与可学习温度参数组。

默认设置是：

- LoRA 参数：使用 lora_learning_rate 和 weight_decay。
- 分类头参数：使用 classifier_learning_rate，且 weight_decay 固定为 0。

这么做的原因是：

- LoRA 参数是在已有知识上做细粒度适配，更新应更稳。
- 分类头是随机初始化的，需要更快收敛。
- 分类头参数量很小，对它施加过强正则通常收益不高。

### 4.9 学习率调度器

当前学习率调度器固定为：

- get_linear_schedule_with_warmup

总训练步数计算方式为：

$$
	ext{total\_steps} = \text{len(train\_loader)} \times \text{num\_epochs}
$$

预热步数为：

$$
	ext{warmup\_steps} = \lfloor \text{total\_steps} \times \text{warmup\_ratio} \rfloor
$$

这里的 warmup_ratio 是按总优化步数比例计算，不是按 epoch 数计算。

### 4.10 损失函数

脚本通过以下配置选择损失函数：

- loss_type = kl_mse
- loss_type = jsd
- loss_type = cross_entropy

当前 lora.json 默认设置的是：

- kl_mse

不同损失的含义：

- kl_mse：同时考虑 KL 散度和均方误差。
- jsd：直接优化 Jensen-Shannon Divergence。
- cross_entropy：对目标分布做 soft cross entropy 监督。

此外，当前实现对 loss 还额外做了数值稳定处理：

- 预测分布和目标分布都先做下界截断。
- 重新归一化后的预测概率再次截断，避免 KL 项在 mask 位置出现 0 与 log 组合导致 NaN。

### 4.11 训练循环

每个 epoch 中，训练逻辑如下：

1. 从 DataLoader 取出一个 batch。
2. 将 input_ids、attention_mask、token_type_ids、labels 移到设备上。
3. 前向传播，得到细粒度选项分布。
4. 根据 loss_type 计算损失。
5. 如果 loss 非有限，则跳过该 batch，并尝试恢复 temperature。
6. 反向传播计算梯度。
7. 执行梯度裁剪，阈值由 max_grad_norm 控制。
8. 如果梯度范数非有限，则跳过该 batch，并尝试恢复 temperature。
9. 调用 optimizer.step() 和 scheduler.step()。
10. 每个 logging_steps 打印平均 loss、两组学习率以及 skipped batch 数量。

因此，即使训练中出现异常 batch，当前实现也不会立刻把整轮训练打穿，而是尽量跳过异常点继续执行。

### 4.12 验证与测试

每个 epoch 结束后，脚本都会在验证集上评估：

- 验证损失
- JSD
- EMD
- 按选项数分组的 JSD

训练结束后，会重新创建一份评估模型，再依次：

1. 加载 full 训练保存的 encoder 权重。
2. 加载 best_model/lora_weights 中的 LoRA adapter。
3. 加载 classifier.bin 中的分类头权重和 temperature_logit。
4. 在测试集上评估并写入 results.json。

---

## 5. 数值稳定性策略

当前 LoRA 脚本专门加入了几层数值稳定保护，目的是避免训练中出现 loss=nan、temperature=nan 或指标计算崩溃。

主要包括：

1. 数据过滤阶段剔除空分布与非正权重样本。
2. 标签分布构造阶段对 NaN、Inf 和负值做清洗。
3. 模型前向阶段把非法 logits 回退为有限值，并避免使用 -inf 作为掩码值。
4. 可学习温度每步更新后做稳定化与裁剪。
5. 训练阶段如果某个 batch 的 loss 或梯度非有限，则直接跳过。
6. 指标计算阶段对预测分布和真实分布做安全归一化，必要时回退为均匀分布。

这套保护主要是为了让长时间训练任务在碰到极端样本或偶发数值问题时仍然可继续运行。

---

## 6. 保存模型

### 6.1 最优模型

当验证集 JSD 优于历史最佳时，会保存到：

```text
best_model/
```

其中包括：

- lora_weights/：LoRA adapter 权重
- classifier.bin：分类头参数与 temperature_logit
- tokenizer_config.json、spm.model 等 tokenizer 文件
- model_config.json：模型结构和温度边界等补充配置

### 6.2 检查点

脚本还会按条件保存 checkpoint，内容包括：

- 当前 epoch
- prediction_head_state_dict
- optimizer_state_dict
- scheduler_state_dict
- best_jsd

检查点路径类似：

```text
checkpoint-epoch-10/training_state.pt
```

---

## 7. 当前 lora.json 配置示例

```json
{
	"base_model_path": "/home/dev/deberta/full/cross_entropy_model/full_train_20260311_032853/best_model",
	"train_data_path": "/home/dev/deberta/data/checked/new-train.json",
	"valid_data_path": "/home/dev/deberta/data/checked/new-valid.json",
	"test_data_path": "/home/dev/deberta/data/checked/new-test.json",
	"output_dir": "./kl_mse_model",
	"loss_type": "kl_mse",
	"learning_rate": 1e-05,
	"lora_learning_rate": 1e-05,
	"classifier_learning_rate": 5e-05,
	"weight_decay": 0.02,
	"num_epochs": 1,
	"warmup_ratio": 0.1,
	"batch_size": 16,
	"max_length": 300,
	"max_grad_norm": 1.0,
	"max_num_options": 12,
	"classifier_hidden_dim": 256,
	"temperature": 1.0,
	"temperature_min": 0.2,
	"temperature_max": 5.0,
	"seed": 42,
	"lora_r": 16,
	"lora_alpha": 32,
	"lora_dropout": 0.1,
	"lora_target_modules": ["query_proj", "key_proj", "value_proj", "dense"],
	"kl_weight": 1.0,
	"mse_weight": 0.2,
	"dataloader_num_workers": 4,
	"print_train_examples": 3,
	"print_predict_examples": 5,
	"logging_steps": 50,
	"save_steps": 100
}
```

---

## 8. 配置项说明

### 8.1 模型与路径

- base_model_path：full 训练输出的 best_model 目录。LoRA 训练会从这里加载 tokenizer 和 encoder 权重。
- train_data_path：训练集路径。
- valid_data_path：验证集路径。
- test_data_path：测试集路径。
- output_dir：LoRA 实验输出根目录。脚本会在该目录下再自动创建带时间戳的子目录。

### 8.2 训练超参数

- loss_type：损失函数类型，可选 kl_mse、jsd、cross_entropy。
- learning_rate：兼容字段，通常作为默认学习率基线。
- lora_learning_rate：LoRA 参数组学习率。
- classifier_learning_rate：分类头与温度参数组学习率。
- weight_decay：LoRA 参数组使用的权重衰减。
- num_epochs：训练轮数。
- warmup_ratio：学习率预热比例。
- batch_size：DataLoader 批次大小。
- max_length：句对编码后的最大序列长度，动态 padding 也不会超过这个上限。
- max_grad_norm：梯度裁剪阈值。
- seed：随机种子。

### 8.3 模型结构相关

- max_num_options：标签向量允许的最大选项数。
- classifier_hidden_dim：分类头中间层维度。
- temperature：可学习温度的初始值。
- temperature_min：温度下界。
- temperature_max：温度上界。

### 8.4 LoRA 相关

- lora_r：LoRA 低秩矩阵秩。
- lora_alpha：LoRA 缩放系数。
- lora_dropout：LoRA dropout。
- lora_target_modules：需要注入 LoRA 的模块名列表。

### 8.5 损失函数相关

- kl_weight：KL 项权重。
- mse_weight：MSE 项权重。

### 8.6 数据与日志相关

- dataloader_num_workers：DataLoader worker 数量。
- print_train_examples：训练开始前打印的训练样例数量。
- print_predict_examples：测试完成后打印的预测样例数量。
- logging_steps：训练阶段每隔多少个 step 打印一次日志。
- save_steps：当前实现按 epoch 判断是否保存检查点，即当 `(epoch + 1) % save_steps == 0` 时才保存。

---

## 9. 输出文件结构

每次运行会生成一个新的实验目录，例如：

```text
kl_mse_model/
└── lora_train_20260311_123456/
		├── config.json
		├── lora_training_log_*.log
		├── results.json
		├── best_model/
		│   ├── lora_weights/
		│   ├── classifier.bin
		│   ├── model_config.json
		│   ├── tokenizer_config.json
		│   ├── special_tokens_map.json
		│   └── spm.model
		└── checkpoint-epoch-*/
				├── lora_weights/
				└── training_state.pt
```

其中：

- config.json：本次训练实际使用的配置快照。
- lora_training_log_*.log：训练日志。
- results.json：最终测试结果和最佳验证结果。
- best_model：验证集表现最优时保存的 LoRA 微调结果。
- checkpoint-epoch-*：周期性保存的训练状态。

---

## 10. 指标说明

- JSD：脚本里记录的是 `1 - Jensen-Shannon distance`，通常越大越好。
- EMD：Earth Mover's Distance，也就是 Wasserstein 距离，通常越小越好。
- jsd_4opts、jsd_5opts 等：表示按选项数分组后的 JSD，便于观察不同选项数样本上的表现差异。

当前 EMD 的计算已经修正为：

- 选项位置索引作为支撑点。
- 概率分布作为权重。

因此它表示的是真正的离散分布搬运距离，而不是把概率数组直接当成样本值计算的结果。

---

## 11. 使用建议

1. base_model_path 应指向 full 训练产出的完整 best_model 目录，并确保其中存在 pytorch_model.bin。
2. 如果显存不足，优先尝试减小 batch_size 或 max_length；当前已经启用动态 padding，通常会比旧版本更省显存。
3. 如果训练较慢但显存仍然富余，可以适当增大 batch_size，以提高吞吐。
4. 如果分类头收敛过慢，可以优先调 classifier_learning_rate；如果 encoder 适配不充分，再考虑调 lora_learning_rate。
5. 如果发现训练中偶发 skipped batch 日志，可以先观察是否只是极少量；如果 skipped 持续很多，再检查学习率、温度边界或数据分布。
6. 如果需要导出结果做横向对比，可以使用 script/export_full_results_to_excel.py 汇总 full 和 lora 目录下的 results.json。
