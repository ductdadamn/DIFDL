#!/usr/bin/env bash
# ==============================================================================
# Build & Verify All 4 DIFDL Test Sets on Server RTX 5060 Ti (Conda-only, no pip)
#
# Compliant with docs/SERVER_RULES.md (runs inside ~/workspaces/difdl_ds/DIFDL,
# enforces server_guard.sh 00:00-18:00 + GPU VRAM check, uses Conda envs only):
#   Test Set 1 (Seen AI)      : T-SROIE (326) + LaMa (200) + SD-1.5 (200)
#   Test Set 2 (Unseen AI)    : AnyText (250) + TextDiffuser-2 (249 paired)
#   Test Set 3 (Stress/Clean) : 183 pristine findit2/test + JPEG QF=70, 50
#   Test Set 4 (Commercial)   : ~30 Gemini / ChatGPT / Canva (Branch A + B)
#   OCR Masks                 : Lossless .png ocr_mask/ for all datasets
#
# Usage:
#   bash scripts/build_all_4_testsets.sh --step summary
#   bash scripts/build_all_4_testsets.sh --step all --refresh-td2
#   bash scripts/build_all_4_testsets.sh --step test4_prep --comm-providers gemini:30
#   GEMINI_API_KEY="..." bash scripts/build_all_4_testsets.sh --step test4_api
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
REFRESH_TD2=0
COMM_PROVIDERS="gemini:15,openai:15"
COMM_SAMPLES=30
IGNORE_WINDOW=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --step) STEP="$2"; shift 2 ;;
        --workspace) WORKSPACE_ROOT="$2"; shift 2 ;;
        --refresh-td2) REFRESH_TD2=1; shift ;;
        --comm-providers) COMM_PROVIDERS="$2"; shift 2 ;;
        --comm-samples) COMM_SAMPLES="$2"; shift 2 ;;
        --ignore-window) IGNORE_WINDOW=1; shift ;;
        -h|--help)
            sed -n '2,23p' "$0"
            exit 0
            ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

cd "${REPO_ROOT}"

DIFDL_PY="${WORKSPACE_ROOT}/envs/difdl/bin/python"
SYNTH_PY="${WORKSPACE_ROOT}/envs/synth/bin/python"
ANYTEXT_PY="${WORKSPACE_ROOT}/envs/anytext/bin/python"
CACHE_ROOT="${WORKSPACE_ROOT}/.cache"

export HF_HOME="${CACHE_ROOT}/huggingface"
export TORCH_HOME="${CACHE_ROOT}/torch"
export MODELSCOPE_CACHE="${CACHE_ROOT}/modelscope"
export PADDLE_PDX_CACHE_HOME="${CACHE_ROOT}/paddlex"
export TMPDIR="/dev/shm"
export OMP_NUM_THREADS=1
export NO_ALBUMENTATIONS_UPDATE=1

guard_check() {
    local extra=()
    if [ "${IGNORE_WINDOW}" -eq 1 ]; then
        extra+=(--ignore-window)
    fi
    if [ -x "${SCRIPT_DIR}/server_guard.sh" ]; then
        bash "${SCRIPT_DIR}/server_guard.sh" --check "${extra[@]}"
    fi
}

require_py() {
    local bin="$1"
    local name="$2"
    if [ ! -x "${bin}" ]; then
        echo "[ERROR] Conda Python '${name}' not found at: ${bin}"
        echo "        Use Conda only (no pip) to prepare the environment first."
        exit 1
    fi
}

count_files() {
    local dir="$1"
    local pat="${2:-*}"
    if [ -d "${dir}" ]; then
        find "${dir}" -maxdepth 1 -type f -name "${pat}" | wc -l
    else
        echo 0
    fi
}

count_files_rec() {
    local dir="$1"
    local pat="${2:-*}"
    if [ -d "${dir}" ]; then
        find "${dir}" -type f -name "${pat}" | wc -l
    else
        echo 0
    fi
}

ensure_splits() {
    if [ ! -f "data_synth/splits/tsroie_test.txt" ] || [ ! -f "data_synth/splits/findit2_clean_test.txt" ]; then
        echo ">>> Generating leakage-free splits..."
        "${DIFDL_PY}" scripts/split_findit2_ids.py --findit2-root findit2 --tsroie-root T-SROIE_test
    fi
}

step_test1() {
    require_py "${DIFDL_PY}" "difdl"
    ensure_splits
    echo "=== [Test Set 1] T-SROIE (326) + LaMa (200) + SD-1.5 (200) ==="

    # 1. T-SROIE byte-exact layout into data_synth/tsroie/
    if [ ! -f "data_synth/qa/tsroie_report.json" ]; then
        "${DIFDL_PY}" scripts/prepare_tsroie.py \
            --tsroie-root T-SROIE_test \
            --splits-dir data_synth/splits \
            --out data_synth
    else
        echo "[OK] T-SROIE already prepared in data_synth/tsroie/"
    fi

    # 2. LaMa + SD-1.5 (resume only if missing)
    local lama_cnt sd15_cnt
    lama_cnt="$(count_files "data_synth/lama/test/images" "*.png")"
    sd15_cnt="$(count_files "data_synth/sd15/test/images" "*.png")"

    if [ "${lama_cnt}" -lt 200 ]; then
        require_py "${SYNTH_PY}" "synth"
        "${SYNTH_PY}" scripts/gen_lama_findit2.py --findit2-root findit2 --manifest data_synth/manifest_lama.jsonl --out data_synth
    fi
    "${DIFDL_PY}" scripts/qa_synth.py --gen lama --out data_synth

    if [ "${sd15_cnt}" -lt 200 ]; then
        require_py "${SYNTH_PY}" "synth"
        "${SYNTH_PY}" scripts/gen_sd15_findit2.py --findit2-root findit2 --manifest data_synth/manifest_sd15.jsonl --out data_synth
    fi
    "${DIFDL_PY}" scripts/qa_synth.py --gen sd15 --out data_synth --pair-root data_synth
}

step_test2() {
    require_py "${DIFDL_PY}" "difdl"
    echo "=== [Test Set 2] Unseen AI: AnyText (250) + TextDiffuser-2 (249 paired) ==="

    local at_cnt
    at_cnt="$(count_files "data_synth/anytext/test/images" "*.png")"
    if [ "${at_cnt}" -lt 250 ]; then
        require_py "${ANYTEXT_PY}" "anytext"
        local at_dir="${WORKSPACE_ROOT}/third_party/AnyText"
        [ -d "${at_dir}" ] || at_dir="${REPO_ROOT}/third_party/AnyText"
        "${ANYTEXT_PY}" scripts/gen_anytext_findit2.py \
            --anytext-dir "${at_dir}" \
            --model "${CACHE_ROOT}/anytext_model" \
            --findit2-root findit2 \
            --manifest data_synth/manifest_anytext.jsonl \
            --out data_synth \
            --fp32
    fi
    "${DIFDL_PY}" scripts/qa_synth.py --gen anytext --out data_synth

    # TextDiffuser-2 official paired runner (uses envs/synth with diffusers==0.29)
    if [ "${REFRESH_TD2}" -eq 1 ] && [ -d "data_synth/textdiffuser" ] && [ ! -f "data_synth/textdiffuser/gen_params.json" ]; then
        local bak="data_synth/_textdiffuser_old_$(date +%Y%m%d_%H%M%S)"
        echo "[INFO] Moving legacy textdiffuser folder (missing gen_params.json) -> ${bak}"
        mv data_synth/textdiffuser "${bak}"
    fi

    local td_cnt
    td_cnt="$(count_files "data_synth/textdiffuser/test/images" "*.png")"
    if [ "${td_cnt}" -lt 249 ]; then
        require_py "${SYNTH_PY}" "synth"
        "${SYNTH_PY}" scripts/gen_textdiffuser_findit2.py \
            --findit2-root findit2 \
            --anytext-manifest data_synth/manifest_anytext.jsonl \
            --out data_synth \
            --steps 20 --guidance 2.5
    fi
    "${DIFDL_PY}" scripts/qa_synth.py --gen textdiffuser --out data_synth --pair-root data_synth
}

step_test3() {
    require_py "${DIFDL_PY}" "difdl"
    ensure_splits
    echo "=== [Test Set 3] 183 Pristine + JPEG Stress (QF=70, QF=50) ==="

    local clean_cnt
    clean_cnt="$(wc -l < data_synth/splits/findit2_clean_test.txt)"
    echo "[OK] findit2_clean_test.txt: ${clean_cnt} pristine receipts"

    local gens=("lama" "sd15" "anytext" "textdiffuser" "tsroie")
    if [ -d "data_synth/commercial/test/images" ] && [ -n "$(ls -A data_synth/commercial/test/images 2>/dev/null || true)" ]; then
        gens+=("commercial")
    fi
    "${DIFDL_PY}" scripts/make_jpeg_stress.py \
        --src data_synth \
        --out data_synth_stress \
        --gens "${gens[@]}"
}

step_test4_prep() {
    require_py "${DIFDL_PY}" "difdl"
    echo "=== [Test Set 4 - Prepare] Selecting ${COMM_SAMPLES} samples (${COMM_PROVIDERS}) ==="
    "${DIFDL_PY}" scripts/gen_commercial_test4.py prepare \
        --findit2-root findit2 \
        --source-manifest data_synth/manifest_anytext.jsonl \
        --manifest data_synth/manifest_commercial.jsonl \
        --out data_synth \
        --num-samples "${COMM_SAMPLES}" \
        --providers "${COMM_PROVIDERS}"
}

step_test4_api() {
    require_py "${DIFDL_PY}" "difdl"
    echo "=== [Test Set 4 - Generate] Running API generation if keys are exported ==="
    if [ -n "${GEMINI_API_KEY:-}" ] || [ -n "${OPENAI_API_KEY:-}" ]; then
        "${DIFDL_PY}" scripts/gen_commercial_test4.py generate \
            --findit2-root findit2 \
            --manifest data_synth/manifest_commercial.jsonl \
            --out data_synth \
            --provider all
    else
        echo "[INFO] Neither GEMINI_API_KEY nor OPENAI_API_KEY is set."
        echo "       Manual option: edit data_synth/commercial/test/inputs/<id>.png via Web ChatGPT/Gemini/Canva,"
        echo "       save outputs to data_synth/commercial/test/raw/<id>.png, then run:"
        echo "         bash scripts/build_all_4_testsets.sh --step test4_pkg"
    fi
}

step_test4_pkg() {
    require_py "${DIFDL_PY}" "difdl"
    echo "=== [Test Set 4 - Package & QA] ==="
    local raw_cnt
    raw_cnt="$(count_files "data_synth/commercial/test/raw" "*")"
    if [ "${raw_cnt}" -eq 0 ]; then
        echo "[SKIP] data_synth/commercial/test/raw/ is empty. Run test4_api or add Web-edited images first."
        return 0
    fi
    "${DIFDL_PY}" scripts/gen_commercial_test4.py package \
        --findit2-root findit2 \
        --manifest data_synth/manifest_commercial.jsonl \
        --out data_synth
    "${DIFDL_PY}" scripts/qa_synth.py --gen commercial --out data_synth --manifest data_synth/manifest_commercial.jsonl
}

step_ocr() {
    require_py "${DIFDL_PY}" "difdl"
    echo "=== [OCR Masks] Extracting lossless .png ocr_mask/ for all datasets ==="
    "${DIFDL_PY}" src/seg_char.py --all-project --ocr-root "${REPO_ROOT}/ocr_mask" --gpu 0
}

step_summary() {
    echo "======================================================================"
    echo " DIFDL 4 Test Sets Inventory"
    echo "======================================================================"
    echo "Test Set 1 (Seen AI):"
    echo "  tsroie/test        : $(count_files "data_synth/tsroie/test/images" "*") (expect 326)"
    echo "  lama/test          : $(count_files "data_synth/lama/test/images" "*.png") (expect 200)"
    echo "  sd15/test          : $(count_files "data_synth/sd15/test/images" "*.png") (expect 200)"
    echo "Test Set 2 (Unseen Open-Source AI):"
    echo "  anytext/test       : $(count_files "data_synth/anytext/test/images" "*.png") (expect 250)"
    echo "  textdiffuser/test  : $(count_files "data_synth/textdiffuser/test/images" "*.png") (expect 249 paired)"
    echo "Test Set 3 (Pristine & JPEG Stress):"
    echo "  findit2_clean_test : $([ -f data_synth/splits/findit2_clean_test.txt ] && wc -l < data_synth/splits/findit2_clean_test.txt || echo 0) (expect 183)"
    echo "  stress .jpg total  : $(count_files_rec "data_synth_stress" "*.jpg")"
    echo "Test Set 4 (Commercial AI Wild Case Study):"
    echo "  inputs prepared    : $(count_files "data_synth/commercial/test/inputs" "*_box_guide.png")"
    echo "  raw AI outputs     : $(count_files "data_synth/commercial/test/raw" "*")"
    echo "  local_blend images : $(count_files "data_synth/commercial/test/images" "*.png")"
    echo "  full_regen images  : $(count_files "data_synth/commercial/test/full_regen" "*.png")"
    echo "OCR Masks (ocr_mask/):"
    echo "  total .png masks   : $(count_files_rec "ocr_mask" "*.png")"
    echo "======================================================================"
}

case "${STEP}" in
    summary)    step_summary ;;
    test1)      guard_check; step_test1 ;;
    test2)      guard_check; step_test2 ;;
    test3)      guard_check; step_test3 ;;
    test4_prep) guard_check; step_test4_prep ;;
    test4_api)  guard_check; step_test4_api ;;
    test4_pkg)  guard_check; step_test4_pkg ;;
    ocr)        guard_check; step_ocr ;;
    all)
        guard_check
        step_test1
        step_test2
        step_test4_prep
        step_test4_api
        step_test4_pkg
        step_test3
        step_ocr
        step_summary
        ;;
    *)
        echo "Unknown --step: ${STEP}"
        exit 1
        ;;
esac
