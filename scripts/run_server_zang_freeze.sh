#!/usr/bin/env bash
# ==============================================================================
# DIFDL Code Freeze (20/12) Pipeline — Optimized for Zang on RTX 5060 Ti 16GB
#
# Compliant with docs/SERVER_RULES.md:
#   - Conda-only Python (~/workspaces/difdl_ds/envs/difdl/bin/python), ZERO pip
#   - Runs strictly inside repo root (~/workspaces/difdl_ds/DIFDL)
#   - Uses TMPDIR=/dev/shm & single-thread BLAS to avoid /tmp I/O & CPU contention
#   - Respects 00:00-18:00 window via scripts/server_guard.sh (--ignore-window optional)
#   - Designed to be submitted cleanly via scripts/gpu_queue.py submit
#
# Scope (complementary to Zam's Windows 4060 run):
#   1. test123_satguard : Infer Moc 2c (1.0/254.5) & Moc 2d (2.0/253.0) on Test Set 1-2-3 (6,555)
#   2. val_maps         : Extract Val OCR + Infer 6 ADCD-family models on Val (~1,014) + Calibrate
#   3. test4_comm       : Extract Commercial v2 OCR + Infer 6-8 models on 63 images (local != fullpage)
#   4. forensic_maps    : Select ~18 curated IDs + Export Moc 2b PPE vs BG-SRM .npz + Render 300 DPI
#   5. rescore          : CPU-only rescoring from saved .npy maps after Kieu locks Val protocol
#   6. pack_handoff     : Package clean bundles for My (300 DPI), Zam (.npy), and Git (light reports)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

if [ -z "${WORKSPACE_ROOT:-}" ]; then
    PARENT_DIR="$(cd "${REPO_ROOT}/.." && pwd)"
    if [[ "${REPO_ROOT}" == /workspace/* ]] || [[ "${REPO_ROOT}" == */workspaces/* ]] || [ -d "${PARENT_DIR}/envs" ]; then
        WORKSPACE_ROOT="${PARENT_DIR}"
    else
        WORKSPACE_ROOT="${HOME}/workspaces/difdl_ds"
    fi
fi

if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -x "${WORKSPACE_ROOT}/envs/difdl/bin/python" ]; then
        PYTHON_BIN="${WORKSPACE_ROOT}/envs/difdl/bin/python"
    else
        PYTHON_BIN="python3"
    fi
fi

# Thread & I/O hygiene on shared RTX 5060 Ti server
export TMPDIR="${TMPDIR:-/dev/shm}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/dev/shm/difdl_mpl_${USER:-user}}"
mkdir -p "${MPLCONFIGDIR}" 2>/dev/null || true
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

STEP="preflight"
IGNORE_WINDOW=0
DATA_SYNTH_ROOT="${DATA_SYNTH_ROOT:-${REPO_ROOT}/data_synth}"
STRESS_ROOT="${STRESS_ROOT:-${REPO_ROOT}/data_synth_stress}"
FINDIT2_ROOT="${FINDIT2_ROOT:-${REPO_ROOT}/findit2}"
OCR_ROOT="${OCR_ROOT:-${REPO_ROOT}/ocr_mask}"
COMMERCIAL_ROOT="${COMMERCIAL_ROOT:-${REPO_ROOT}/commercial-test-v2}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/results_freeze_zang}"

DCT_MODE="${DCT_MODE:-native_jpeg}"
AGG="${AGG:-max}"
TOP_PERCENT="${TOP_PERCENT:-0.1}"
PIXEL_THR="${PIXEL_THR:-0.5}"
IMAGE_THR="${IMAGE_THR:-0.5}"
IMAGE_THR_JSON="${IMAGE_THR_JSON:-}"
THR_CRITERION="${THR_CRITERION:-youden_j}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --step) STEP="$2"; shift 2 ;;
        --out-root) OUT_ROOT="$2"; shift 2 ;;
        --commercial-root) COMMERCIAL_ROOT="$2"; shift 2 ;;
        --data-synth-root) DATA_SYNTH_ROOT="$2"; shift 2 ;;
        --stress-root) STRESS_ROOT="$2"; shift 2 ;;
        --findit2-root) FINDIT2_ROOT="$2"; shift 2 ;;
        --ocr-root) OCR_ROOT="$2"; shift 2 ;;
        --dct-mode) DCT_MODE="$2"; shift 2 ;;
        --agg) AGG="$2"; shift 2 ;;
        --top-percent) TOP_PERCENT="$2"; shift 2 ;;
        --pixel-threshold) PIXEL_THR="$2"; shift 2 ;;
        --image-threshold) IMAGE_THR="$2"; shift 2 ;;
        --image-thresholds-json) IMAGE_THR_JSON="$2"; shift 2 ;;
        --threshold-criterion) THR_CRITERION="$2"; shift 2 ;;
        --ignore-window) IGNORE_WINDOW=1; shift ;;
        -h|--help)
            sed -n '2,23p' "$0"
            exit 0
            ;;
        *) echo "[ERROR] Unknown argument: $1" >&2; exit 1 ;;
    esac
done

resolve_first_file() {
    local env_val="$1"
    shift
    if [ -n "${env_val}" ] && [ -f "${env_val}" ]; then
        echo "${env_val}"
        return 0
    fi
    local cand
    for cand in "$@"; do
        # shellcheck disable=SC2086
        for expanded in ${cand}; do
            if [ -f "${expanded}" ]; then
                echo "${expanded}"
                return 0
            fi
        done
    done
    echo ""
}

ADCD_ORIG_CKPT="$(resolve_first_file "${ADCD_ORIG_CKPT:-}" "${REPO_ROOT}/weights/ADCDNet.pth")"
MOC1_CKPT="$(resolve_first_file "${MOC1_CKPT:-}" \
    "${REPO_ROOT}/exp_out/moc1_finetune_6040/ckpt/best.pth" \
    "${REPO_ROOT}/moc1_finetune_6040_*/exp_out/moc1_finetune_6040/ckpt/best.pth")"
MOC2A_CKPT="$(resolve_first_file "${MOC2A_CKPT:-}" \
    "${REPO_ROOT}/exp_out/moc2_vanilla_6040/ckpt/best.pth" \
    "${REPO_ROOT}/moc2_srm_*/exp_out/moc2_vanilla_6040/ckpt/best.pth")"
MOC2B_CKPT="$(resolve_first_file "${MOC2B_CKPT:-}" \
    "${REPO_ROOT}/exp_out/moc2_bgsrm_6040/ckpt/best.pth" \
    "${REPO_ROOT}/moc2_srm_*/exp_out/moc2_bgsrm_6040/ckpt/best.pth")"
MOC2C_CKPT="$(resolve_first_file "${MOC2C_CKPT:-}" \
    "${REPO_ROOT}/exp_out/moc2_bgsrm_satguard_6040/ckpt/best.pth" \
    "${REPO_ROOT}/result_moc2_*/exp_out/moc2_bgsrm_satguard_6040/ckpt/best.pth")"
MOC2D_CKPT="$(resolve_first_file "${MOC2D_CKPT:-}" \
    "${REPO_ROOT}/exp_out/moc2_bgsrm_sat253_6040/ckpt/best.pth" \
    "${REPO_ROOT}/result_moc2_*/exp_out/moc2_bgsrm_sat253_6040/ckpt/best.pth")"

# Optional external baselines (skipped automatically if absent on server)
TRUFOR_REPO="${TRUFOR_REPO:-${REPO_ROOT}/third_party/TruFor}"
TRUFOR_CKPT="$(resolve_first_file "${TRUFOR_CKPT:-}" "${REPO_ROOT}/weights/trufor.pth.tar")"
DTD_REPO="${DTD_REPO:-${REPO_ROOT}/third_party/DocTamper}"
DTD_CKPT="$(resolve_first_file "${DTD_CKPT:-}" "${REPO_ROOT}/weights/DTD/dtd_doctamper.pth")"

guard_check() {
    if [ -x "${REPO_ROOT}/scripts/server_guard.sh" ]; then
        if [ "${IGNORE_WINDOW}" -eq 1 ]; then
            bash "${REPO_ROOT}/scripts/server_guard.sh" --ignore-window --check
        else
            bash "${REPO_ROOT}/scripts/server_guard.sh" --check
        fi
    fi
}

require_ckpt() {
    local label="$1"
    local path="$2"
    if [ -z "${path}" ] || [ ! -f "${path}" ]; then
        echo "[ERROR] Missing checkpoint for ${label}. Export env override or place under exp_out/." >&2
        exit 1
    fi
}

step_preflight() {
    echo "======================================================================"
    echo " DIFDL Code Freeze Preflight (RTX 5060 Ti Server — Zang Scope)"
    echo "======================================================================"
    echo "Python       : ${PYTHON_BIN}"
    echo "Repo root    : ${REPO_ROOT}"
    echo "Out root     : ${OUT_ROOT}"
    echo "TMPDIR       : ${TMPDIR}"
    echo "--- Data Roots ---"
    for lbl in DATA_SYNTH_ROOT STRESS_ROOT FINDIT2_ROOT OCR_ROOT COMMERCIAL_ROOT; do
        val="${!lbl}"
        if [ -d "${val}" ]; then
            echo "  [OK]   ${lbl}: ${val}"
        else
            echo "  [MISS] ${lbl}: ${val}"
        fi
    done
    echo "--- Checkpoints (ADCD-Net family) ---"
    for pair in \
        "adcdnet_zeroshot:${ADCD_ORIG_CKPT}" \
        "moc1:${MOC1_CKPT}" \
        "moc2a_vanilla:${MOC2A_CKPT}" \
        "moc2b_bgsrm:${MOC2B_CKPT}" \
        "moc2c_satguard:${MOC2C_CKPT}" \
        "moc2d_sat253:${MOC2D_CKPT}"
    do
        name="${pair%%:*}"
        ckpt="${pair#*:}"
        if [ -n "${ckpt}" ] && [ -f "${ckpt}" ]; then
            echo "  [OK]   ${name}: ${ckpt}"
        else
            echo "  [MISS] ${name}"
        fi
    done
    echo "--- Optional External Baselines (handled by Zam if absent) ---"
    echo "  trufor : ${TRUFOR_CKPT:-<skip>} (repo: ${TRUFOR_REPO})"
    echo "  dtd    : ${DTD_CKPT:-<skip>} (repo: ${DTD_REPO})"
    echo "======================================================================"
}

build_test123_manifest() {
    local out_csv="${OUT_ROOT}/manifests/test123_canonical.csv"
    mkdir -p "$(dirname "${out_csv}")"
    if [ ! -f "${out_csv}" ]; then
        echo "[MANIFEST] Building canonical Test Set 1-2-3 manifest (6,555 rows, no beta commercial)..." >&2
        "${PYTHON_BIN}" "${REPO_ROOT}/scripts/build_benchmark_manifest.py" \
            --release-root "${DATA_SYNTH_ROOT}" \
            --data-synth-root "${DATA_SYNTH_ROOT}" \
            --stress-root "${STRESS_ROOT}" \
            --findit2-root "${FINDIT2_ROOT}" \
            --ocr-root "${OCR_ROOT}" \
            --splits test \
            --verify-pair-bytes \
            --out "${out_csv}" >&2
    fi
    echo "${out_csv}"
}

step_test123_satguard() {
    require_ckpt "moc2c_satguard" "${MOC2C_CKPT}"
    require_ckpt "moc2d_sat253" "${MOC2D_CKPT}"
    local manifest
    manifest="$(build_test123_manifest)"

    echo "=== [Test 1-2-3] Inference Moc 2c (SatGuard 1.0/254.5) ==="
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_benchmark_infer.py" \
        --manifest "${manifest}" --model-type bgsrm --ckpt "${MOC2C_CKPT}" \
        --dct-mode "${DCT_MODE}" --out-dir "${OUT_ROOT}/test123/moc2c_satguard/maps" --resume

    echo "=== [Test 1-2-3] Inference Moc 2d (SatGuard 2.0/253.0) ==="
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_benchmark_infer.py" \
        --manifest "${manifest}" --model-type bgsrm --ckpt "${MOC2D_CKPT}" \
        --dct-mode "${DCT_MODE}" --out-dir "${OUT_ROOT}/test123/moc2d_sat253/maps" --resume

    local eval_dir="${OUT_ROOT}/test123/eval_satguard_${DCT_MODE}_${AGG}_$(date +%Y%m%d_%H%M%S)"
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/eval_metrics.py" \
        --manifest "${manifest}" \
        --pred "moc2c_satguard=${OUT_ROOT}/test123/moc2c_satguard/maps" \
        --pred "moc2d_sat253=${OUT_ROOT}/test123/moc2d_sat253/maps" \
        --aggregation "${AGG}" --top-percent "${TOP_PERCENT}" \
        --pixel-threshold "${PIXEL_THR}" --image-threshold "${IMAGE_THR}" \
        --out "${eval_dir}"
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/summarize_benchmark.py" \
        --eval-dir "${eval_dir}" --out "${eval_dir}/summary_tables" \
        --model-order moc2c_satguard moc2d_sat253
    echo "[OK] Test Set 1-2-3 SatGuard eval saved -> ${eval_dir}"
}

step_test123_all_adcd() {
    local manifest
    manifest="$(build_test123_manifest)"
    local pred_args=()
    for pair in \
        "adcdnet_zeroshot:adcdnet:${ADCD_ORIG_CKPT}" \
        "moc1:adcdnet:${MOC1_CKPT}" \
        "moc2a_vanilla:bgsrm:${MOC2A_CKPT}" \
        "moc2b_bgsrm:bgsrm:${MOC2B_CKPT}" \
        "moc2c_satguard:bgsrm:${MOC2C_CKPT}" \
        "moc2d_sat253:bgsrm:${MOC2D_CKPT}"
    do
        IFS=":" read -r name mtype ckpt <<< "${pair}"
        if [ -z "${ckpt}" ] || [ ! -f "${ckpt}" ]; then
            echo "[SKIP] ${name}: checkpoint not found"
            continue
        fi
        echo "=== [Test 1-2-3] Inference ${name} (${mtype}) ==="
        "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_benchmark_infer.py" \
            --manifest "${manifest}" --model-type "${mtype}" --ckpt "${ckpt}" \
            --dct-mode "${DCT_MODE}" --out-dir "${OUT_ROOT}/test123/${name}/maps" --resume
        pred_args+=(--pred "${name}=${OUT_ROOT}/test123/${name}/maps")
    done

    local eval_dir="${OUT_ROOT}/test123/eval_all_adcd_${DCT_MODE}_${AGG}_$(date +%Y%m%d_%H%M%S)"
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/eval_metrics.py" \
        --manifest "${manifest}" "${pred_args[@]}" \
        --aggregation "${AGG}" --top-percent "${TOP_PERCENT}" \
        --pixel-threshold "${PIXEL_THR}" --image-threshold "${IMAGE_THR}" \
        --out "${eval_dir}"
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/summarize_benchmark.py" \
        --eval-dir "${eval_dir}" --out "${eval_dir}/summary_tables" \
        --model-order adcdnet_zeroshot moc1 moc2a_vanilla moc2b_bgsrm moc2c_satguard moc2d_sat253
}

step_val_maps() {
    echo "=== [Val] Extracting missing Val OCR masks (clean receipts + pristine crops) ==="
    "${PYTHON_BIN}" "${REPO_ROOT}/src/seg_char.py" --all-project --ocr-root "${OCR_ROOT}" --gpu 0

    local val_manifest="${OUT_ROOT}/manifests/val_canonical.csv"
    mkdir -p "$(dirname "${val_manifest}")"
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/build_benchmark_manifest.py" \
        --release-root "${DATA_SYNTH_ROOT}" \
        --data-synth-root "${DATA_SYNTH_ROOT}" \
        --findit2-root "${FINDIT2_ROOT}" \
        --ocr-root "${OCR_ROOT}" \
        --splits val --no-stress --verify-pair-bytes \
        --out "${val_manifest}"

    local pred_args=()
    for pair in \
        "adcdnet_zeroshot:adcdnet:${ADCD_ORIG_CKPT}" \
        "moc1:adcdnet:${MOC1_CKPT}" \
        "moc2a_vanilla:bgsrm:${MOC2A_CKPT}" \
        "moc2b_bgsrm:bgsrm:${MOC2B_CKPT}" \
        "moc2c_satguard:bgsrm:${MOC2C_CKPT}" \
        "moc2d_sat253:bgsrm:${MOC2D_CKPT}"
    do
        IFS=":" read -r name mtype ckpt <<< "${pair}"
        if [ -z "${ckpt}" ] || [ ! -f "${ckpt}" ]; then
            echo "[SKIP] ${name}: checkpoint not found"
            continue
        fi
        echo "=== [Val] Inference ${name} (${mtype}) ==="
        "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_benchmark_infer.py" \
            --manifest "${val_manifest}" --split val --model-type "${mtype}" --ckpt "${ckpt}" \
            --dct-mode "${DCT_MODE}" --out-dir "${OUT_ROOT}/val/${name}/maps" --resume
        pred_args+=(--pred "${name}=${OUT_ROOT}/val/${name}/maps")
    done

    if [ ${#pred_args[@]} -gt 0 ]; then
        echo "=== [Val] Calibrating thresholds on Val-only ==="
        "${PYTHON_BIN}" "${REPO_ROOT}/scripts/calibrate_val_thresholds.py" \
            --manifest "${val_manifest}" "${pred_args[@]}" \
            --aggregations max topk:0.1 topk:0.5 topk:1.0 \
            --control-population full_receipt \
            --out-dir "${OUT_ROOT}/val/calibration"
    fi
}

step_test4_comm() {
    if [ ! -d "${COMMERCIAL_ROOT}" ]; then
        echo "[ERROR] COMMERCIAL_ROOT not found: ${COMMERCIAL_ROOT}" >&2
        echo "        Pass --commercial-root /path/to/commercial-test-v2 when Mỹ's zip is extracted." >&2
        exit 1
    fi

    echo "=== [Test Set 4] Extracting PaddleOCR masks for commercial-test-v2 ==="
    "${PYTHON_BIN}" "${REPO_ROOT}/src/seg_char.py" \
        --commercial-v2-root "${COMMERCIAL_ROOT}" --ocr-root "${OCR_ROOT}" --gpu 0

    local comm_csv="${OUT_ROOT}/manifests/commercial_test4.csv"
    mkdir -p "$(dirname "${comm_csv}")"
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/prepare_commercial_csv.py" \
        --commercial-root "${COMMERCIAL_ROOT}" \
        --ocr-root "${OCR_ROOT}" \
        --out "${comm_csv}"

    local pred_args=()
    if [ -n "${TRUFOR_CKPT}" ] && [ -f "${TRUFOR_CKPT}" ] && [ -d "${TRUFOR_REPO}" ]; then
        "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_benchmark_infer.py" \
            --manifest "${comm_csv}" --model-type trufor \
            --external-repo "${TRUFOR_REPO}" --ckpt "${TRUFOR_CKPT}" \
            --out-dir "${OUT_ROOT}/test4_comm/trufor/maps" --resume
        pred_args+=(--pred "trufor=${OUT_ROOT}/test4_comm/trufor/maps")
    fi
    if [ -n "${DTD_CKPT}" ] && [ -f "${DTD_CKPT}" ] && [ -d "${DTD_REPO}" ]; then
        "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_benchmark_infer.py" \
            --manifest "${comm_csv}" --model-type dtd \
            --external-repo "${DTD_REPO}" --ckpt "${DTD_CKPT}" --dct-mode "${DCT_MODE}" \
            --out-dir "${OUT_ROOT}/test4_comm/dtd/maps" --resume
        pred_args+=(--pred "dtd=${OUT_ROOT}/test4_comm/dtd/maps")
    fi

    for pair in \
        "adcdnet_zeroshot:adcdnet:${ADCD_ORIG_CKPT}" \
        "moc1:adcdnet:${MOC1_CKPT}" \
        "moc2a_vanilla:bgsrm:${MOC2A_CKPT}" \
        "moc2b_bgsrm:bgsrm:${MOC2B_CKPT}" \
        "moc2c_satguard:bgsrm:${MOC2C_CKPT}" \
        "moc2d_sat253:bgsrm:${MOC2D_CKPT}"
    do
        IFS=":" read -r name mtype ckpt <<< "${pair}"
        if [ -z "${ckpt}" ] || [ ! -f "${ckpt}" ]; then
            echo "[SKIP] ${name}: checkpoint not found"
            continue
        fi
        echo "=== [Test Set 4] Inference ${name} (${mtype}) ==="
        "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_benchmark_infer.py" \
            --manifest "${comm_csv}" --model-type "${mtype}" --ckpt "${ckpt}" \
            --dct-mode "${DCT_MODE}" --out-dir "${OUT_ROOT}/test4_comm/${name}/maps" --resume
        pred_args+=(--pred "${name}=${OUT_ROOT}/test4_comm/${name}/maps")
    done

    local eval_dir="${OUT_ROOT}/test4_comm/eval_${DCT_MODE}_${AGG}_$(date +%Y%m%d_%H%M%S)"
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/eval_metrics.py" \
        --manifest "${comm_csv}" "${pred_args[@]}" \
        --aggregation "${AGG}" --top-percent "${TOP_PERCENT}" \
        --pixel-threshold "${PIXEL_THR}" --image-threshold "${IMAGE_THR}" \
        --out "${eval_dir}"
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/summarize_benchmark.py" \
        --eval-dir "${eval_dir}" --out "${eval_dir}/summary_tables" \
        --model-order trufor dtd adcdnet_zeroshot moc1 moc2a_vanilla moc2b_bgsrm moc2c_satguard moc2d_sat253
    echo "[OK] Test Set 4 commercial_table.md -> ${eval_dir}/summary_tables/commercial_table.md"
}

step_forensic_maps() {
    require_ckpt "moc2b_bgsrm" "${MOC2B_CKPT}"
    local manifest
    manifest="$(build_test123_manifest)"
    local froot="${OUT_ROOT}/forensic_moc2b"
    local id_list="${froot}/forensic_case_ids.txt"
    mkdir -p "${froot}"

    local sel_args=(
        --manifest "${manifest}"
        --out-ids "${id_list}"
        --per-group 2
        --clean-contrast 4
    )
    if [ -f "${REPO_ROOT}/results_benchmark/error_cases.csv" ]; then
        sel_args+=(--error-cases "${REPO_ROOT}/results_benchmark/error_cases.csv")
    fi
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/export_forensic_bundle.py" select "${sel_args[@]}"

    echo "=== [Forensic] Exporting PPE & BG-SRM .npz dumps for Moc 2b ==="
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_benchmark_infer.py" \
        --manifest "${manifest}" --id-list "${id_list}" \
        --model-type bgsrm --ckpt "${MOC2B_CKPT}" --dct-mode "${DCT_MODE}" \
        --export-forensic-maps "${froot}/npz" \
        --out-dir "${froot}/moc2b_maps" --resume

    local plot_args=(
        --manifest "${manifest}"
        --id-list "${id_list}"
        --forensic-dir "${froot}/npz"
        --out-dir "${froot}/figures_300dpi"
        --dpi 300
    )
    if [ -n "${MOC2A_CKPT}" ] && [ -f "${MOC2A_CKPT}" ]; then
        "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_benchmark_infer.py" \
            --manifest "${manifest}" --id-list "${id_list}" \
            --model-type bgsrm --ckpt "${MOC2A_CKPT}" --dct-mode "${DCT_MODE}" \
            --out-dir "${froot}/moc2a_maps" --resume
        plot_args+=(--vanilla-maps "${froot}/moc2a_maps")
    fi

    echo "=== [Forensic] Rendering 300 DPI figures for My ==="
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/export_forensic_bundle.py" plot "${plot_args[@]}"
}

step_rescore() {
    local manifest="${RESCORE_MANIFEST:-${OUT_ROOT}/manifests/test123_canonical.csv}"
    local maps_parent="${RESCORE_MAPS_ROOT:-${OUT_ROOT}/test123}"
    if [ ! -f "${manifest}" ]; then
        echo "[ERROR] Manifest not found: ${manifest} (set RESCORE_MANIFEST=...)" >&2
        exit 1
    fi

    local pred_args=()
    local mname
    for mname in trufor dtd adcdnet_zeroshot moc1 moc2a_vanilla moc2b_bgsrm moc2c_satguard moc2d_sat253; do
        if [ -d "${maps_parent}/${mname}/maps" ]; then
            pred_args+=(--pred "${mname}=${maps_parent}/${mname}/maps")
        elif [ -d "${maps_parent}/${mname}_maps" ]; then
            pred_args+=(--pred "${mname}=${maps_parent}/${mname}_maps")
        fi
    done
    if [ ${#pred_args[@]} -eq 0 ]; then
        echo "[ERROR] No prediction map directories found under ${maps_parent}" >&2
        exit 1
    fi

    local tag="${DCT_MODE}_${AGG}"
    if [ "${AGG}" = "topk" ]; then
        tag="${tag}_${TOP_PERCENT}"
    fi
    local eval_dir="${OUT_ROOT}/rescore_${tag}_$(date +%Y%m%d_%H%M%S)"
    local extra_thr=()
    if [ -n "${IMAGE_THR_JSON}" ] && [ -f "${IMAGE_THR_JSON}" ]; then
        extra_thr+=(--image-thresholds-json "${IMAGE_THR_JSON}" --threshold-criterion "${THR_CRITERION}")
    fi

    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/eval_metrics.py" \
        --manifest "${manifest}" "${pred_args[@]}" \
        --aggregation "${AGG}" --top-percent "${TOP_PERCENT}" \
        --pixel-threshold "${PIXEL_THR}" --image-threshold "${IMAGE_THR}" \
        "${extra_thr[@]}" \
        --out "${eval_dir}"
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/summarize_benchmark.py" \
        --eval-dir "${eval_dir}" --out "${eval_dir}/summary_tables" \
        --model-order trufor dtd adcdnet_zeroshot moc1 moc2a_vanilla moc2b_bgsrm moc2c_satguard moc2d_sat253
    echo "[OK] Rescored tables -> ${eval_dir}/summary_tables"
}

step_pack_handoff() {
    local hdir="${OUT_ROOT}/handoff"
    local light="${hdir}/handoff_light_reports"
    mkdir -p "${hdir}" "${light}"

    # 1. Bundle for My (300 DPI PNGs + npz + README)
    if [ -d "${OUT_ROOT}/forensic_moc2b/figures_300dpi" ]; then
        (
            cd "${OUT_ROOT}/forensic_moc2b"
            "${PYTHON_BIN}" -c "import shutil; shutil.make_archive('${hdir}/handoff_to_my_forensic_300dpi', 'zip', '.', 'figures_300dpi')"
        )
        echo "[PACK] My bundle  -> ${hdir}/handoff_to_my_forensic_300dpi.zip"
    fi

    # 2. Bundle for Zam (.npy maps for Moc 2c/2d, Test 4, Val + manifests)
    local zam_items=()
    for rel in \
        "manifests" \
        "test123/moc2c_satguard" \
        "test123/moc2d_sat253" \
        "test4_comm" \
        "val"
    do
        if [ -e "${OUT_ROOT}/${rel}" ]; then
            zam_items+=("${rel}")
        fi
    done
    if [ ${#zam_items[@]} -gt 0 ]; then
        tar -C "${OUT_ROOT}" -czf "${hdir}/handoff_to_zam_moc2cd_test4_val.tar.gz" "${zam_items[@]}"
        echo "[PACK] Zam bundle -> ${hdir}/handoff_to_zam_moc2cd_test4_val.tar.gz"
    fi

    # 3. Light report bundle (< 5 MB, safe for Git)
    find "${OUT_ROOT}" -maxdepth 4 -type f \( -name "*.csv" -o -name "*.md" -o -name "*.json" \) \
        ! -name "per_image.csv" -exec cp --parents -t "${light}" {} + 2>/dev/null || true
    echo "[PACK] Light Git  -> ${light}"
}

case "${STEP}" in
    preflight)        step_preflight ;;
    test123_satguard) guard_check; step_test123_satguard ;;
    test123_all_adcd) guard_check; step_test123_all_adcd ;;
    val_maps)         guard_check; step_val_maps ;;
    test4_comm)       guard_check; step_test4_comm ;;
    forensic_maps)    guard_check; step_forensic_maps ;;
    rescore)          step_rescore ;;
    pack_handoff)     step_pack_handoff ;;
    zang_all)
        guard_check
        step_preflight
        step_test123_satguard
        step_val_maps
        step_forensic_maps
        if [ -d "${COMMERCIAL_ROOT}" ]; then
            step_test4_comm
        else
            echo "[INFO] Skipping test4_comm because ${COMMERCIAL_ROOT} is not present yet."
        fi
        step_pack_handoff
        ;;
    *)
        echo "[ERROR] Unknown --step: ${STEP}" >&2
        exit 1
        ;;
esac
