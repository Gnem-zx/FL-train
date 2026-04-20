
# 安装工具
pip install -U "huggingface_hub[cli]"

# 设置环境变量
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export HF_ENDPOINT=https://hf-mirror.com

# 下载模型
hf download google-t5/t5-base --local-dir /models/t5-base

hf download google-t5/t5-small --local-dir /models/t5-small

hf download google-t5/t5-large --local-dir /models/t5-large