#!/bin/bash

# 定义路径变量
JSD_PATH="/home/dev/deberta/out/t5-large/full/jsd"
KL_PATH="/home/dev/deberta/out/t5-large/full/kl_mse"
JSD_8e06="full_train_20260401_060654"
JSD_1e05="full_train_20260401_060656"
KL_8e06="full_train_20260401_060832"
KL_1e05="full_train_20260401_060834"

# 间隔时间：2秒
SLEEP_TIME=2

cd /home/dev/deberta/train || exit


# 第一阶段 lora训练采用 jsd损失函数
echo "===== 开始执行第 1 个任务 jsd8e06训练模型进行jsd的lora训练  ====="
python -m lora.lora_train --u 0  --lr 2e-4 --loss jsd \
 --full-model "${JSD_PATH}/${JSD_8e06}/best_model" > /dev/null 2>&1 &

sleep $SLEEP_TIME

echo "===== 开始执行第 2 个任务 jsd1e05训练模型进行jsd的lora训练  ====="
python -m lora.lora_train --u 1  --lr 2e-4 --loss jsd \
  --full-model "${JSD_PATH}/${JSD_1e05}/best_model" > /dev/null 2>&1 &

sleep $SLEEP_TIME

echo "===== 开始执行第 3 个任务 kl_mse8e06训练模型进行jsd的lora训练  ====="
python -m lora.lora_train --u 2  --lr 2e-4 --loss jsd \
 --full-model "${KL_PATH}/${KL_8e06}/best_model" > /dev/null 2>&1 &

sleep $SLEEP_TIME

echo "===== 开始执行第 4 个任务 kl_mse1e05训练模型进行jsd的lora训练  ====="
python -m lora.lora_train --u 3  --lr 2e-4 --loss jsd \
--full-model "${KL_PATH}/${KL_1e05}/best_model"    > /dev/null 2>&1 &

sleep $SLEEP_TIME



# 第二阶段 lora训练采用 kl_mse损失函数
echo "===== 开始执行第 5 个任务 jsd8e06训练模型进行kl_mse的lora训练  ====="
python -m lora.lora_train --u 4  --lr 2e-4 --loss kl_mse \
--full-model "${JSD_PATH}/${JSD_8e06}/best_model" > /dev/null 2>&1 &

sleep $SLEEP_TIME

echo "===== 开始执行第 6 个任务 jsd1e05训练模型进行kl_mse的lora训练  ====="
python -m lora.lora_train --u 5  --lr 2e-4 --loss kl_mse \
--full-model "${JSD_PATH}/${JSD_1e05}/best_model" > /dev/null 2>&1 &

sleep $SLEEP_TIME

echo "===== 开始执行第 7 个任务 kl_mse8e06训练模型进行kl_mse的lora训练  ====="
python -m lora.lora_train --u 6  --lr 2e-4 --loss kl_mse \
 --full-model "${KL_PATH}/${KL_8e06}/best_model" > /dev/null 2>&1 &

sleep $SLEEP_TIME

echo "===== 开始执行第 8 个任务 kl_mse1e05训练模型进行kl_mse的lora训练  ====="
python -m lora.lora_train --u 7  --lr 2e-4 --loss kl_mse \
 --full-model "${KL_PATH}/${KL_1e05}/best_model"
