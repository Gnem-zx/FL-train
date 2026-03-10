FROM docker.1ms.run/pytorch/pytorch:2.2.2-cuda12.1-cudnn8-runtime

# 换源 + 安装基础工具（单层合并，减少镜像体积）
RUN rm -f /etc/apt/apt.conf.d/docker-clean && \
    sed -i 's/archive.ubuntu.com/mirrors.aliyun.com/g' /etc/apt/sources.list && \
    apt-get update && apt-get install -y --no-install-recommends \
    openssh-server \
    git \
    vim \
    sudo \
    curl \
    wget \
    htop \
    tmux \
    tree \
    net-tools \
    iputils-ping \
    lsof \
    unzip \
    && rm -rf /var/lib/apt/lists/* && \
    mkdir /var/run/sshd

# 创建用户 + SSH 目录（单层完成）
RUN useradd -m dev && \
    echo "dev ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers && \
    mkdir -p /home/dev/.ssh && \
    chmod 700 /home/dev/.ssh && \
    chown -R dev:dev /home/dev/.ssh

ENV PIP_NO_CACHE_DIR=1 \
    PIP_PROGRESS_BAR=off \
    PATH=/opt/conda/bin:$PATH \
    SHELL=/bin/bash

# 安装 Python 依赖（利用构建缓存，requirements.txt 不变则跳过）
WORKDIR /deberta
COPY requirements.txt ./
RUN pip install --no-cache-dir -U pip && \
    pip install --no-cache-dir \
    --timeout 90 \
    --retries 3 \
    -r requirements.txt 


EXPOSE 22
CMD ["/usr/sbin/sshd", "-D"]