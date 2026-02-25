# CUDA + Ubuntu base (works well with NVIDIA Container Toolkit)
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HOME=/workspace/.cache/huggingface \
    TRANSFORMERS_CACHE=/workspace/.cache/huggingface \
    HF_HUB_ENABLE_HF_TRANSFER=1

WORKDIR /workspace

# OS deps
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-venv python3-pip git curl ca-certificates \
      build-essential \
    && rm -rf /var/lib/apt/lists/*

# (Optional) faster HF downloads
RUN pip3 install -U pip && pip3 install -U hf_transfer

# Python deps (pin versions to keep the sample reproducible)
# Note: torch is installed via pip; if your base image / driver combo has issues,
# use PyTorch's CUDA-specific index or start from a PyTorch CUDA image instead.
COPY requirements.txt /workspace/requirements.txt
RUN pip3 install -r /workspace/requirements.txt

# Copy project
COPY . /workspace

# Default: show help
CMD ["bash", "-lc", "ls -la && echo 'Container is ready. Use docker compose to run scripts.'"]