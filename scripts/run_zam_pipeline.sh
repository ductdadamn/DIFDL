#!/usr/bin/env bash
# End-to-end execution template for Zam's benchmark tasks (Tasks 12-15).
# Uses locally downloaded DIFDL, FindItAgain, ADCD-Net, TruFor and DTD assets by default.
# Set environment variables below to override paths or include team checkpoints/masks.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

# ---- 1. Required inputs (update to match your server / machine paths) ----
RELEASE_ROOT="${RELEASE_ROOT:-${REPO_ROOT}/downloads/difdl-synth-v2/dataset}"
FINDIT2_ROOT="${FINDIT2_ROOT:-${REPO_ROOT}/downloads/findit2}"
OCR_ROOT="${OCR_ROOT:-${REPO_ROOT}/ocr_mask}"
COMMERCIAL_CSV="${COMMERCIAL_CSV:-}"

ADCD_ORIG_CKPT="${ADCD_ORIG_CKPT:-${REPO_ROOT}/weights/ADCDNet.pth}"
MOC1_CKPT="${MOC1_CKPT:-${REPO_ROOT}/exp_out/moc1_finetune_6040/ckpt/best.pth}"
MOC2A_CKPT="${MOC2A_CKPT:-${REPO_ROOT}/exp_out/moc2_vanilla_6040/ckpt/best.pth}"
MOC2B_CKPT="${MOC2B_CKPT:-${REPO_ROOT}/exp_out/moc2_bgsrm_6040/ckpt/best.pth}"
MOC2C_CKPT="${MOC2C_CKPT:-${REPO_ROOT}/exp_out/moc2_bgsrm_satguard_6040/ckpt/best.pth}"
MOC2D_CKPT="${MOC2D_CKPT:-${REPO_ROOT}/exp_out/moc2_bgsrm_sat253_6040/ckpt/best.pth}"

TRUFOR_REPO="${TRUFOR_REPO:-${REPO_ROOT}/third_party/TruFor}"
TRUFOR_CKPT="${TRUFOR_CKPT:-${REPO_ROOT}/weights/trufor.pth.tar}"
DTD_REPO="${DTD_REPO:-${REPO_ROOT}/third_party/DocTamper}"
DTD_CKPT="${DTD_CKPT:-${REPO_ROOT}/weights/DTD/dtd_doctamper.pth}"

# ---- 2. Protocol settings (confirm final values with Kieu before final freeze) ----
DCT_MODE="${DCT_MODE:-native_jpeg}"       # native_jpeg | reencode_qf100
AGGREGATION="${AGGREGATION:-max}"          # max | topk
TOP_PERCENT="${TOP_PERCENT:-1.0}"
PIXEL_THR="${PIXEL_THR:-0.5}"
IMAGE_THR="${IMAGE_THR:-0.5}"

OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/results_zam}"
MANIFEST="${OUT_ROOT}/manifests/benchmark_test.csv"

# ---- 3. Build verified manifest (Task 12) ----
MANIFEST_ARGS=(
    --release-root "${RELEASE_ROOT}"
    --findit2-root "${FINDIT2_ROOT}"
    --ocr-root "${OCR_ROOT}"
    --splits test
    --verify-checksums
    --verify-pair-bytes
    --out "${MANIFEST}"
)
if [[ -n "${COMMERCIAL_CSV}" ]]; then
    MANIFEST_ARGS+=(--commercial-csv "${COMMERCIAL_CSV}")
fi

"${PYTHON_BIN}" "${REPO_ROOT}/scripts/build_benchmark_manifest.py" "${MANIFEST_ARGS[@]}"

# ---- 4. Run inference for each available model (Tasks 13, 14, 15) ----
PRED_ARGS=()

if [[ -n "${TRUFOR_REPO}" && -n "${TRUFOR_CKPT}" && -f "${TRUFOR_CKPT}" ]]; then
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_benchmark_infer.py" \
        --manifest "${MANIFEST}" --model-type trufor \
        --external-repo "${TRUFOR_REPO}" --ckpt "${TRUFOR_CKPT}" \
        --out-dir "${OUT_ROOT}/zero_shot/trufor_maps" --resume
    PRED_ARGS+=(--pred "trufor=${OUT_ROOT}/zero_shot/trufor_maps")
fi

if [[ -n "${DTD_REPO}" && -n "${DTD_CKPT}" && -f "${DTD_CKPT}" ]]; then
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_benchmark_infer.py" \
        --manifest "${MANIFEST}" --model-type dtd \
        --external-repo "${DTD_REPO}" --ckpt "${DTD_CKPT}" \
        --dct-mode "${DCT_MODE}" \
        --out-dir "${OUT_ROOT}/zero_shot/dtd_maps" --resume
    PRED_ARGS+=(--pred "dtd=${OUT_ROOT}/zero_shot/dtd_maps")
fi

if [[ -f "${ADCD_ORIG_CKPT}" ]]; then
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_benchmark_infer.py" \
        --manifest "${MANIFEST}" --model-type adcdnet --ckpt "${ADCD_ORIG_CKPT}" \
        --dct-mode "${DCT_MODE}" \
        --out-dir "${OUT_ROOT}/zero_shot/adcdnet_maps" --resume
    PRED_ARGS+=(--pred "adcdnet_zeroshot=${OUT_ROOT}/zero_shot/adcdnet_maps")
fi

if [[ -f "${MOC1_CKPT}" ]]; then
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_benchmark_infer.py" \
        --manifest "${MANIFEST}" --model-type adcdnet --ckpt "${MOC1_CKPT}" \
        --dct-mode "${DCT_MODE}" \
        --out-dir "${OUT_ROOT}/moc1/maps" --resume
    PRED_ARGS+=(--pred "moc1=${OUT_ROOT}/moc1/maps")
fi

if [[ -f "${MOC2A_CKPT}" ]]; then
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_benchmark_infer.py" \
        --manifest "${MANIFEST}" --model-type bgsrm --ckpt "${MOC2A_CKPT}" \
        --dct-mode "${DCT_MODE}" \
        --out-dir "${OUT_ROOT}/moc2a_vanilla/maps" --resume
    PRED_ARGS+=(--pred "moc2a_vanilla=${OUT_ROOT}/moc2a_vanilla/maps")
fi

if [[ -f "${MOC2B_CKPT}" ]]; then
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_benchmark_infer.py" \
        --manifest "${MANIFEST}" --model-type bgsrm --ckpt "${MOC2B_CKPT}" \
        --dct-mode "${DCT_MODE}" \
        --export-forensic-maps "${OUT_ROOT}/moc2b_bgsrm/forensic_maps" \
        --out-dir "${OUT_ROOT}/moc2b_bgsrm/maps" --resume
    PRED_ARGS+=(--pred "moc2b_bgsrm=${OUT_ROOT}/moc2b_bgsrm/maps")
fi

if [[ -f "${MOC2C_CKPT}" ]]; then
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_benchmark_infer.py" \
        --manifest "${MANIFEST}" --model-type bgsrm --ckpt "${MOC2C_CKPT}" \
        --dct-mode "${DCT_MODE}" \
        --out-dir "${OUT_ROOT}/moc2c_satguard/maps" --resume
    PRED_ARGS+=(--pred "moc2c_satguard=${OUT_ROOT}/moc2c_satguard/maps")
fi

if [[ -f "${MOC2D_CKPT}" ]]; then
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_benchmark_infer.py" \
        --manifest "${MANIFEST}" --model-type bgsrm --ckpt "${MOC2D_CKPT}" \
        --dct-mode "${DCT_MODE}" \
        --out-dir "${OUT_ROOT}/moc2d_sat253/maps" --resume
    PRED_ARGS+=(--pred "moc2d_sat253=${OUT_ROOT}/moc2d_sat253/maps")
fi

if [[ ${#PRED_ARGS[@]} -eq 0 ]]; then
    echo "[STOP] No model checkpoints found; nothing to score."
    exit 1
fi

# ---- 5. Score & summarize into report-ready tables + error cases ----
EVAL_OUT="${OUT_ROOT}/comparison/eval_${DCT_MODE}_${AGGREGATION}"
if [[ -e "${EVAL_OUT}" ]]; then
    echo "[STOP] Evaluation output already exists: ${EVAL_OUT}"
    echo "Choose a new OUT_ROOT or archive the previous results before rerunning."
    exit 1
fi
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/eval_metrics.py" \
    --manifest "${MANIFEST}" \
    "${PRED_ARGS[@]}" \
    --aggregation "${AGGREGATION}" \
    --top-percent "${TOP_PERCENT}" \
    --pixel-threshold "${PIXEL_THR}" \
    --image-threshold "${IMAGE_THR}" \
    --out "${EVAL_OUT}"

"${PYTHON_BIN}" "${REPO_ROOT}/scripts/summarize_benchmark.py" \
    --eval-dir "${EVAL_OUT}" \
    --out "${OUT_ROOT}/comparison" \
    --model-order trufor dtd adcdnet_zeroshot moc1 moc2a_vanilla moc2b_bgsrm moc2c_satguard moc2d_sat253
