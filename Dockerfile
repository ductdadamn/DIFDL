# ==============================================================================
# DIFDL Code Freeze Container (v1.0-freeze)
# Target Hardware: NVIDIA RTX 5060 Ti 16GB (Blackwell sm_120, CUDA 12.8)
#
# Build (on server):
#   docker build -t difdl:v1.0-freeze .
#
# Run smoke test (GPU):
#   docker run --rm --gpus all --shm-size=16g \
#     -v "$(pwd)/weights:/workspace/DIFDL/weights:ro" \
#     difdl:v1.0-freeze python scripts/verify_bgsrm.py
# ==============================================================================

ARG BASE_IMAGE=pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime
FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.title="DIFDL Code Freeze" \
      org.opencontainers.image.description="Document Image Forgery Detection & Localization (ADCD-Net + BG-SRM)" \
      org.opencontainers.image.version="v1.0-freeze"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TMPDIR=/dev/shm \
    MPLCONFIGDIR=/tmp/matplotlib \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

# System dependencies required for jpeg2dct (libjpeg-dev + gcc) and OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libjpeg-dev \
        libgl1 \
        libglib2.0-0 \
        git \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/DIFDL

# Install pinned Python dependencies without overwriting base PyTorch cu128
COPY requirements-docker-cu128.txt /workspace/DIFDL/requirements-docker-cu128.txt
RUN pip install --no-cache-dir --no-deps --upgrade pip >/dev/null 2>&1 || true \
    && pip install --no-cache-dir -r /workspace/DIFDL/requirements-docker-cu128.txt

# Copy frozen source code, scripts, tests, and lightweight result reports
# (Heavy datasets/weights/checkpoints are excluded by .dockerignore and mounted at runtime)
COPY . /workspace/DIFDL

ENV PYTHONPATH="/workspace/DIFDL/src:/workspace/DIFDL/scripts:${PYTHONPATH}"

CMD ["bash"]
