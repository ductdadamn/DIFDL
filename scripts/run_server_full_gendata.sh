#!/usr/bin/env bash
# ==============================================================================
# Server RTX 5060 Ti (00:00 - 18:00 daily window) — Full From-Scratch Gen Data
#
# Runs the entire data generation pipeline from scratch without Kaggle:
#   split   : scripts/split_findit2_ids.py (findit2 + T-SROIE_test)
#   prep    : scripts/select_edit_regions.py (PaddleOCR) + select_sd15_regions.py
#   lama    : Setup isolated synth env (cu128) + gen_lama_findit2.py + qa_synth
#   sd15    : gen_sd15_findit2.py (strength=0.55) + qa_synth (--pair-root)
#   anytext : Download AnyText weights if needed + gen_anytext_findit2.py + qa_synth
#   td2     : Setup isolated textdiffuser2 env + gen_textdiffuser_findit2.py + qa_synth
#   stress  : scripts/make_jpeg_stress.py (QF 70 & 50 on all test sets)
#   ocr     : src/seg_char.py --all-project (lossless .png masks in ocr_mask/)
#   all     : Run all steps in order (resumable; stops cleanly at --stop-at-hour)
#
# Usage:
#   bash scripts/run_server_full_gendata.sh --step all
#   bash scripts/run_server_full_gendata.sh --step lama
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

STEP="all"
STOP_HOUR=18
IGNORE_WINDOW=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --step) STEP="$2"; shift 2 ;;
        --workspace) WORKSPACE_ROOT="$2"; shift 2 ;;
        --stop-at-hour) STOP_HOUR="$2"; shift 2 ;;
        --ignore-window) IGNORE_WINDOW=1; shift ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

check_window() {
    local now_h now_hm ans
    now_h="$(date +%H)"
    now_hm="$(date +%H:%M)"
    if [ "${IGNORE_WINDOW}" -eq 0 ] && [ "$((10#${now_h}))" -ge "${STOP_HOUR}" ]; then
        if [ -t 0 ]; then
            read -r -p "[WINDOW] Current time is ${now_hm} (>= ${STOP_HOUR}:00). Do you have permission to run overtime? [y/N]: " ans
            case "${ans}" in
                y|Y|yes|YES)
                    IGNORE_WINDOW=1
                    echo "[OK] Overtime permission granted for this session (past ${STOP_HOUR}:00)."
                    return 0
                    ;;
            esac
        fi
        echo "[STOP] Current hour ${now_hm} >= ${STOP_HOUR}:00 (server window 00:00-${STOP_HOUR}:00)."
        echo "       Re-run tomorrow or pass --ignore-window to override."
        exit 0
    fi
}

DIFDL_PY="${WORKSPACE_ROOT}/envs/difdl/bin/python"
SYNTH_PREFIX="${WORKSPACE_ROOT}/envs/synth"
SYNTH_PY="${SYNTH_PREFIX}/bin/python"
ANYTEXT_PY="${WORKSPACE_ROOT}/envs/anytext/bin/python"
TD2_PY="${WORKSPACE_ROOT}/envs/textdiffuser2/bin/python"
CACHE_ROOT="${WORKSPACE_ROOT}/.cache"

export CONDA_PKGS_DIRS="${CACHE_ROOT}/conda_pkgs"
export PIP_CACHE_DIR="${CACHE_ROOT}/pip"
export HF_HOME="${CACHE_ROOT}/huggingface"
export TORCH_HOME="${CACHE_ROOT}/torch"
export MODELSCOPE_CACHE="${CACHE_ROOT}/modelscope"
export PADDLE_PDX_CACHE_HOME="${CACHE_ROOT}/paddlex"
export TMPDIR="/dev/shm"
export OMP_NUM_THREADS=1
export NO_ALBUMENTATIONS_UPDATE=1

cd "${REPO_ROOT}"

locate_conda() {
    if ! command -v conda >/dev/null 2>&1; then
        for cand in \
            "/opt/conda/etc/profile.d/conda.sh" \
            "/opt/anaconda3/etc/profile.d/conda.sh" \
            "/miniconda3/etc/profile.d/conda.sh" \
            "/opt/miniconda3/etc/profile.d/conda.sh" \
            "${HOME}/anaconda3/etc/profile.d/conda.sh" \
            "${HOME}/miniconda3/etc/profile.d/conda.sh"; do
            if [ -f "${cand}" ]; then
                # shellcheck disable=SC1090
                source "${cand}"
                break
            fi
        done
    fi
    local conda_base
    conda_base="$(conda info --base)"
    # shellcheck disable=SC1091
    source "${conda_base}/etc/profile.d/conda.sh"
}

ensure_synth_env() {
    if [ -x "${SYNTH_PY}" ] && "${SYNTH_PY}" -c "import simple_lama_inpainting, diffusers" >/dev/null 2>&1; then
        return 0
    fi
    echo ">>> Setting up isolated synth env (LaMa + SD-1.5) at ${SYNTH_PREFIX}..."
    locate_conda
    if [ ! -d "${SYNTH_PREFIX}" ]; then
        conda create -y -p "${SYNTH_PREFIX}" python=3.10
    fi
    local cuda_tag="cu121"
    if nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -qE "RTX 50|RTX PRO|B100|B200|GB200"; then
        cuda_tag="cu128"
    fi
    local pip="${SYNTH_PREFIX}/bin/pip"
    "${pip}" install --upgrade pip
    if [ "${cuda_tag}" = "cu128" ]; then
        "${pip}" install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    else
        "${pip}" install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121
    fi
    "${pip}" install \
        "simple-lama-inpainting==0.1.2" \
        "diffusers==0.29.2" \
        "transformers>=4.35,<4.46" \
        "accelerate>=0.25" \
        "safetensors" \
        "huggingface_hub>=0.20" \
        "Pillow>=9.5.0,<10.0.0" \
        "numpy<2.0" \
        "scipy" \
        "tqdm"
}

step_split() {
    check_window
    echo "=== [1/8] Splitting findit2 & T-SROIE_test (Zero Data Leakage) ==="
    "${DIFDL_PY}" scripts/split_findit2_ids.py --findit2-root findit2 --tsroie-root T-SROIE_test
}

step_prep() {
    check_window
    echo "=== [2/8] Running PaddleOCR + Region Selection (LaMa / AnyText / SD-1.5) ==="
    "${DIFDL_PY}" scripts/select_edit_regions.py --findit2-root findit2 --ocr-source paddle --out data_synth
    "${DIFDL_PY}" scripts/select_sd15_regions.py --findit2-root findit2 --out data_synth
}

step_lama() {
    check_window
    echo "=== [3/8] Generating LaMa Removal (1000 train / 200 val / 200 test) ==="
    ensure_synth_env
    "${SYNTH_PY}" scripts/gen_lama_findit2.py \
        --findit2-root findit2 \
        --manifest data_synth/manifest_lama.jsonl \
        --out data_synth
    "${SYNTH_PY}" scripts/qa_synth.py --gen lama --out data_synth
}

step_sd15() {
    check_window
    echo "=== [4/8] Generating SD-1.5 Removal (500 train / 100 val / 200 test, strength=0.55) ==="
    ensure_synth_env
    "${SYNTH_PY}" scripts/gen_sd15_findit2.py \
        --findit2-root findit2 \
        --manifest data_synth/manifest_sd15.jsonl \
        --out data_synth
    "${SYNTH_PY}" scripts/qa_synth.py --gen sd15 --out data_synth --pair-root data_synth
}

step_anytext() {
    check_window
    echo "=== [5/8] Generating AnyText (250 Unseen Test Set 2) ==="
    local at_dir="${WORKSPACE_ROOT}/third_party/AnyText"
    if [ ! -d "${at_dir}" ]; then
        at_dir="${REPO_ROOT}/third_party/AnyText"
    fi
    if [ ! -d "${at_dir}" ]; then
        mkdir -p "$(dirname "${at_dir}")"
        git clone --depth 1 https://github.com/tyxsspa/AnyText.git "${at_dir}"
        (cd "${at_dir}" && git checkout 3d4a260 || true)
    fi

    # Ensure Arial_Unicode.ttf exists for AnyText
    if [ ! -f "${at_dir}/font/Arial_Unicode.ttf" ]; then
        mkdir -p "${at_dir}/font"
        local ttf
        ttf="$("${DIFDL_PY}" -c 'import matplotlib, os; print(os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data/fonts/ttf/DejaVuSans.ttf"))' 2>/dev/null || true)"
        if [ -f "${ttf}" ]; then
            cp "${ttf}" "${at_dir}/font/Arial_Unicode.ttf"
        fi
    fi

    local at_model_dir="${CACHE_ROOT}/anytext_model"
    if [ ! -f "${at_model_dir}/.done" ]; then
        echo ">>> Downloading AnyText v1.1.3 weights to ${at_model_dir}..."
        bash scripts/download_anytext_model.sh "${at_model_dir}"
    fi

    local py_bin="${ANYTEXT_PY}"
    if [ ! -x "${py_bin}" ]; then
        py_bin="${REPO_ROOT}/.venv_anytext/bin/python"
        if [ ! -x "${py_bin}" ]; then
            bash scripts/setup_anytext.sh
        fi
    fi

    "${py_bin}" scripts/gen_anytext_findit2.py \
        --anytext-dir "${at_dir}" \
        --model "${at_model_dir}" \
        --findit2-root findit2 \
        --manifest data_synth/manifest_anytext.jsonl \
        --out data_synth \
        --fp32
    "${DIFDL_PY}" scripts/qa_synth.py --gen anytext --out data_synth
}

step_td2() {
    check_window
    echo "=== [6/8] Generating TextDiffuser-2 (175 Unseen Test Set 2) ==="
    if [ ! -x "${TD2_PY}" ]; then
        bash scripts/setup_textdiffuser2.sh --workspace "${WORKSPACE_ROOT}"
    fi
    local td2_stop_hour="${STOP_HOUR}"
    if [ "${IGNORE_WINDOW}" -eq 1 ]; then
        td2_stop_hour="-1"
    fi
    "${TD2_PY}" scripts/gen_textdiffuser_findit2.py \
        --findit2-root findit2 \
        --source-manifest data_synth/manifest_anytext.jsonl \
        --out data_synth \
        --stop-at-hour "${td2_stop_hour}"
    "${TD2_PY}" scripts/qa_synth.py --gen textdiffuser --out data_synth
}

step_stress() {
    check_window
    echo "=== [7/8] Creating JPEG Stress Test (QF 70 & 50) ==="
    "${DIFDL_PY}" scripts/make_jpeg_stress.py \
        --src data_synth \
        --out data_synth_stress \
        --gens lama sd15 anytext textdiffuser
}

step_ocr() {
    check_window
    echo "=== [8/8] Extracting lossless .png OCR masks into ocr_mask/ ==="
    "${DIFDL_PY}" src/seg_char.py --all-project --ocr-root "${REPO_ROOT}/ocr_mask" --gpu 0
}

case "${STEP}" in
    split)   step_split ;;
    prep)    step_prep ;;
    lama)    step_lama ;;
    sd15)    step_sd15 ;;
    anytext) step_anytext ;;
    td2)     step_td2 ;;
    stress)  step_stress ;;
    ocr)     step_ocr ;;
    all)
        step_split
        step_prep
        step_lama
        step_sd15
        step_anytext
        step_td2
        step_stress
        step_ocr
        ;;
    *)
        echo "Unknown --step: ${STEP} (expected: split|prep|lama|sd15|anytext|td2|stress|ocr|all)"
        exit 1
        ;;
esac
