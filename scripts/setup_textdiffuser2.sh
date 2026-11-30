#!/usr/bin/env bash
# ==============================================================================
# Isolated Conda env for TextDiffuser-2 Inpainting (Unseen Test Set 2)
# Supports RTX 5060 Ti (Blackwell sm_120 -> PyTorch cu128) and older GPUs (cu121).
# Keeps all env files & HF caches inside WORKSPACE_ROOT (never touches main difdl env).
#
# Usage:
#   bash scripts/setup_textdiffuser2.sh
#   bash scripts/setup_textdiffuser2.sh --workspace /workspace/difdl_ds
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ -z "${WORKSPACE_ROOT:-}" ]; then
    PARENT_DIR="$(cd "${REPO_ROOT}/.." && pwd)"
    if [[ "${REPO_ROOT}" == /workspace/* ]] || [[ "${REPO_ROOT}" == */workspaces/* ]] || [ -d "${PARENT_DIR}/envs" ]; then
        WORKSPACE_ROOT="${PARENT_DIR}"
    else
        WORKSPACE_ROOT="/workspace/difdl_ds"
    fi
fi

CUDA_TAG="auto"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --workspace) WORKSPACE_ROOT="$2"; shift 2 ;;
        --cuda) CUDA_TAG="$2"; shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

if [ "${CUDA_TAG}" = "auto" ]; then
    GPU_NAMES="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true)"
    if echo "${GPU_NAMES}" | grep -qE "RTX 50|RTX PRO|B100|B200|GB200"; then
        CUDA_TAG="cu128"
    else
        CUDA_TAG="cu121"
    fi
fi

ENV_PREFIX="${WORKSPACE_ROOT}/envs/textdiffuser2"
CACHE_ROOT="${WORKSPACE_ROOT}/.cache"
TD2_REPO="${REPO_ROOT}/third_party/textdiffuser-2"

mkdir -p "${WORKSPACE_ROOT}/envs" "${CACHE_ROOT}/conda_pkgs" "${CACHE_ROOT}/pip" "${CACHE_ROOT}/huggingface" "${CACHE_ROOT}/tmp"
export CONDA_PKGS_DIRS="${CACHE_ROOT}/conda_pkgs"
export PIP_CACHE_DIR="${CACHE_ROOT}/pip"
export HF_HOME="${CACHE_ROOT}/huggingface"
export TMPDIR="${CACHE_ROOT}/tmp"

# Locate conda
if ! command -v conda >/dev/null 2>&1; then
    for cand in \
        "/opt/conda/etc/profile.d/conda.sh" \
        "/opt/anaconda3/etc/profile.d/conda.sh" \
        "/opt/miniconda3/etc/profile.d/conda.sh" \
        "/usr/local/anaconda3/etc/profile.d/conda.sh" \
        "/workspace/anaconda3/etc/profile.d/conda.sh" \
        "/workspace/miniconda3/etc/profile.d/conda.sh" \
        "${HOME}/anaconda3/etc/profile.d/conda.sh" \
        "${HOME}/miniconda3/etc/profile.d/conda.sh"; do
        if [ -f "${cand}" ]; then
            # shellcheck disable=SC1090
            source "${cand}"
            break
        fi
    done
fi

CONDA_BASE="$(conda info --base)"
# shellcheck disable=SC1091
source "${CONDA_BASE}/etc/profile.d/conda.sh"

echo "======================================================================"
echo " TextDiffuser-2 Setup"
echo " Env prefix : ${ENV_PREFIX}"
echo " CUDA tag   : ${CUDA_TAG}"
echo " HF cache   : ${HF_HOME}"
echo "======================================================================"

if [ ! -d "${ENV_PREFIX}" ]; then
    conda create -y -p "${ENV_PREFIX}" python=3.10
fi

PY="${ENV_PREFIX}/bin/python"
PIP="${ENV_PREFIX}/bin/pip"

# 1. Install PyTorch matching GPU architecture (cu128 for RTX 5060 Ti sm_120)
if [ "${CUDA_TAG}" = "cu128" ]; then
    "${PIP}" install --upgrade pip
    "${PIP}" install torch torchvision --index-url https://download.pytorch.org/whl/cu128
else
    "${PIP}" install --upgrade pip
    "${PIP}" install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121
fi

# 2. Install TextDiffuser-2 custom diffusers + core deps
"${PIP}" install \
    "git+https://github.com/JingyeChen/diffusers_td2.git" \
    "transformers>=4.35,<4.46" \
    "accelerate>=0.25" \
    "huggingface_hub>=0.20,<0.26" \
    "safetensors" \
    "Pillow>=10.0,<12" \
    "numpy<2.0" \
    "opencv-python-headless" \
    "scipy" \
    "tqdm"

# 3. Sparse-clone microsoft/unilm textdiffuser-2 reference scripts (for attention_processor patch & reference)
if [ ! -d "${TD2_REPO}" ]; then
    mkdir -p "${REPO_ROOT}/third_party"
    git clone --depth 1 --filter=blob:none --sparse https://github.com/microsoft/unilm.git "${REPO_ROOT}/third_party/_unilm_tmp"
    (cd "${REPO_ROOT}/third_party/_unilm_tmp" && git sparse-checkout set textdiffuser-2)
    mv "${REPO_ROOT}/third_party/_unilm_tmp/textdiffuser-2" "${TD2_REPO}"
    rm -rf "${REPO_ROOT}/third_party/_unilm_tmp"
fi

# Apply author's attention_processor.py float/half fix if present in assets
if [ -f "${TD2_REPO}/assets/attention_processor.py" ]; then
    DIFFUSERS_DIR="$("${PY}" -c 'import diffusers, os; print(os.path.dirname(diffusers.__file__))')"
    cp "${TD2_REPO}/assets/attention_processor.py" "${DIFFUSERS_DIR}/models/attention_processor.py"
    echo "[OK] Applied TextDiffuser-2 attention_processor.py patch"
fi

"${PY}" -c "import torch, diffusers, transformers; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'Diffusers:', diffusers.__version__)"
echo "[DONE] TextDiffuser-2 environment ready at ${ENV_PREFIX}"
