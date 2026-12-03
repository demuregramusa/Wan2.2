FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3-pip \
    git \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    rsync \
    openssh-client \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.11 /usr/bin/python && \
    python -m pip install --upgrade pip

WORKDIR /opt/Wan2.2
COPY requirements.txt /opt/Wan2.2/requirements.txt
COPY req_no_flash.txt /opt/Wan2.2/req_no_flash.txt

# Install PyTorch CUDA + Wan2.2 dependencies (skips flash-attn build hang cleanly if absent)
RUN pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124 && \
    pip install -r /opt/Wan2.2/req_no_flash.txt || pip install -r /opt/Wan2.2/requirements.txt

COPY . /opt/Wan2.2

ENV WAN_DIR=/opt/Wan2.2 \
    WAN_CKPT_DIR=/models/Wan2.2-TI2V-5B \
    WAN_AUTO_SYNC=1

CMD ["python", "/opt/Wan2.2/gpu_worker/worker.py"]
