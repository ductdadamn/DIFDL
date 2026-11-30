#!/usr/bin/env bash
# ==============================================================================
# Server RTX 5060 Ti (00:00 - 18:00 daily window) — Gen Data Pipeline for Zang
#
# Steps (selectable via --step):
#   download : Pull My's Kaggle v1 outputs (nb01-prep, nb02-lama, nb03-anytext,
#              nb04-sd15, and optionally nb05-jpeg v3 with --with-nb05)
#   split    : Run scripts/split_findit2_ids.py --tsroie-root T-SROIE_test
#   td2      : Setup isolated TextDiffuser-2 env (cu128) + generate ~175 Test Set 2
#              samples + run qa_synth.py --gen textdiffuser
#   ocr      : Run src/seg_char.py --all-project to extract lossless .png ocr_mask/
#   all      : Run download -> split -> td2 -> ocr in order
#
# Usage:
#   bash scripts/run_server_gendata.sh --step download
#   bash scripts/run_server_gendata.sh --step split
#   bash scripts/run_server_gendata.sh --step td2
#   bash scripts/run_server_gendata.sh --step ocr
#   bash scripts/run_server_gendata.sh --step all --with-nb05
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
WITH_NB05=0
STOP_HOUR=18
IGNORE_WINDOW=0
KAGGLE_USER="mitepiccagole"
TD2_SMOKE=5

while [[ $# -gt 0 ]]; do
    case "$1" in
        --step) STEP="$2"; shift 2 ;;
        --workspace) WORKSPACE_ROOT="$2"; shift 2 ;;
        --with-nb05) WITH_NB05=1; shift ;;
        --stop-at-hour) STOP_HOUR="$2"; shift 2 ;;
        --ignore-window) IGNORE_WINDOW=1; shift ;;
        --kaggle-user) KAGGLE_USER="$2"; shift 2 ;;
        --td2-smoke) TD2_SMOKE="$2"; shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# Enforce 00:00 - 18:00 server usage window
NOW_HOUR="$(date +%H)"
if [ "${IGNORE_WINDOW}" -eq 0 ] && [ "$((10#${NOW_HOUR}))" -ge "${STOP_HOUR}" ]; then
    echo "[STOP] Current local hour is ${NOW_HOUR}:xx (>= ${STOP_HOUR}:00). Server window is 00:00-${STOP_HOUR}:00."
    echo "       Pass --ignore-window to override if needed."
    exit 0
fi

DIFDL_PY="${WORKSPACE_ROOT}/envs/difdl/bin/python"
TD2_PY="${WORKSPACE_ROOT}/envs/textdiffuser2/bin/python"
CACHE_ROOT="${WORKSPACE_ROOT}/.cache"
KAGGLE_DL_DIR="${WORKSPACE_ROOT}/kaggle_downloads"

export HF_HOME="${CACHE_ROOT}/huggingface"
export TORCH_HOME="${CACHE_ROOT}/torch"
export PADDLE_PDX_CACHE_HOME="${CACHE_ROOT}/paddlex"
export TMPDIR="/dev/shm"
export OMP_NUM_THREADS=1

cd "${REPO_ROOT}"

check_difdl_py() {
    if [ ! -x "${DIFDL_PY}" ]; then
        echo "[ERROR] Main env python not found at ${DIFDL_PY}. Run: bash scripts/setup_workspace_conda.sh"
        exit 1
    fi
}

step_download() {
    echo "=== [1/4] Downloading Kaggle outputs (owner: ${KAGGLE_USER}) ==="
    KAGGLE_BIN="$(command -v kaggle || true)"
    if [ -z "${KAGGLE_BIN}" ] && [ -x "${WORKSPACE_ROOT}/envs/difdl/bin/kaggle" ]; then
        KAGGLE_BIN="${WORKSPACE_ROOT}/envs/difdl/bin/kaggle"
    fi
    if [ -z "${KAGGLE_BIN}" ]; then
        echo "[ERROR] 'kaggle' CLI not found. Install in main env: ${WORKSPACE_ROOT}/envs/difdl/bin/pip install kaggle"
        echo "        And place your API token at ~/.kaggle/kaggle.json (chmod 600)."
        exit 1
    fi

    mkdir -p "${KAGGLE_DL_DIR}" "${REPO_ROOT}/data_synth" "${REPO_ROOT}/data_synth_stress"

    NOTEBOOKS=("nb01-prep" "nb02-lama" "nb03-anytext" "nb04-sd15")
    if [ "${WITH_NB05}" -eq 1 ]; then
        NOTEBOOKS+=("nb05-jpeg")
    else
        echo "[INFO] Skipping nb05-jpeg (pass --with-nb05 once My finishes v3)."
    fi

    for nb in "${NOTEBOOKS[@]}"; do
        OUT_SUB="${KAGGLE_DL_DIR}/${nb}"
        mkdir -p "${OUT_SUB}"
        echo ">>> Pulling ${KAGGLE_USER}/${nb} -> ${OUT_SUB}"
        "${KAGGLE_BIN}" kernels output "${KAGGLE_USER}/${nb}" -p "${OUT_SUB}"

        # Sync extracted data_synth/ and data_synth_stress/ into repo root
        if [ -d "${OUT_SUB}/data_synth" ]; then
            cp -rn "${OUT_SUB}/data_synth/." "${REPO_ROOT}/data_synth/" 2>/dev/null || cp -ru "${OUT_SUB}/data_synth/." "${REPO_ROOT}/data_synth/"
        fi
        if [ -d "${OUT_SUB}/data_synth_stress" ]; then
            cp -rn "${OUT_SUB}/data_synth_stress/." "${REPO_ROOT}/data_synth_stress/" 2>/dev/null || cp -ru "${OUT_SUB}/data_synth_stress/." "${REPO_ROOT}/data_synth_stress/"
        fi
    done
    echo "[OK] Kaggle outputs synced into ${REPO_ROOT}/data_synth"
}

step_split() {
    echo "=== [2/4] Running split_findit2_ids.py --tsroie-root T-SROIE_test ==="
    check_difdl_py
    "${DIFDL_PY}" scripts/split_findit2_ids.py --findit2-root findit2 --tsroie-root T-SROIE_test
    echo "[OK] Splits written to data_synth/splits/"
}

step_td2() {
    echo "=== [3/4] Generating TextDiffuser-2 Test Set 2 (~175 replacement samples) ==="
    if [ ! -x "${TD2_PY}" ]; then
        echo ">>> Setting up isolated TextDiffuser-2 conda env..."
        bash scripts/setup_textdiffuser2.sh --workspace "${WORKSPACE_ROOT}"
    fi

    if [ ! -f "${REPO_ROOT}/data_synth/manifest_anytext.jsonl" ]; then
        echo "[ERROR] Missing data_synth/manifest_anytext.jsonl. Run --step download (nb01-prep) first."
        exit 1
    fi

    if [ "${TD2_SMOKE}" -gt 0 ]; then
        echo ">>> Smoke test (${TD2_SMOKE} samples)..."
        "${TD2_PY}" scripts/gen_textdiffuser_findit2.py \
            --findit2-root findit2 \
            --source-manifest data_synth/manifest_anytext.jsonl \
            --out data_synth \
            --limit "${TD2_SMOKE}" \
            --stop-at-hour "${STOP_HOUR}"
    fi

    echo ">>> Running full TextDiffuser-2 generation (resumable, stops cleanly at ${STOP_HOUR}:00)..."
    "${TD2_PY}" scripts/gen_textdiffuser_findit2.py \
        --findit2-root findit2 \
        --source-manifest data_synth/manifest_anytext.jsonl \
        --out data_synth \
        --stop-at-hour "${STOP_HOUR}"

    echo ">>> Running QA check on TextDiffuser-2..."
    "${TD2_PY}" scripts/qa_synth.py --gen textdiffuser --out data_synth
    echo "[OK] TextDiffuser-2 generation & QA complete."
}

step_ocr() {
    echo "=== [4/4] Extracting lossless .png OCR masks into ocr_mask/ ==="
    check_difdl_py
    "${DIFDL_PY}" src/seg_char.py --all-project --ocr-root "${REPO_ROOT}/ocr_mask" --gpu 0
    echo "[OK] OCR mask extraction complete."
}

case "${STEP}" in
    download) step_download ;;
    split)    step_split ;;
    td2)      step_td2 ;;
    ocr)      step_ocr ;;
    all)
        step_download
        step_split
        step_td2
        step_ocr
        ;;
    *)
        echo "Unknown --step: ${STEP} (expected: download|split|td2|ocr|all)"
        exit 1
        ;;
esac
