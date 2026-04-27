
## 环境安装

```sh

# 设置conda环境
echo "source /opt/conda/etc/profile.d/conda.sh" >> ~/.bashrc
echo "conda activate base" >> ~/.bashrc
source ~/.bashrc

# 安装uv
pip install uv 

# 设置py312解释器下载加速地址
export UV_PYTHON_INSTALL_MIRROR=https://mirrors.ustc.edu.cn/github-release/astral-sh/python-build-standalone/
uv python install 3.12

# 安装py312环境
uv venv --python 3.12

export UV_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ 
uv pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/ 

```