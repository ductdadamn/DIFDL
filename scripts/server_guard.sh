#!/usr/bin/env bash
# ==============================================================================
# DIFDL Shared Server Guard (RTX 5060 Ti 16GB — Zang & Quag)
#
# Enforces shared server hygiene before running any script or training job:
#   1. Working directory check : must run inside ~/workspaces/difdl_ds/DIFDL
#   2. Usage window check      : 00:00 - 18:00 (asks [y/N] overtime if TTY)
#   3. Conda-only policy       : blocks pip / pip3 / python -m pip
#   4. GPU & active task check : runs nvidia-smi + checks GPU compute processes
#                                and active Python training jobs
#
# Usage:
#   # Check-only (pre-flight check before launching a job):
#   bash scripts/server_guard.sh --check
#
#   # Wrap any command with all guards:
#   bash scripts/server_guard.sh -- python scripts/run_moc2_srm.py --check-only
#
#   # Overtime override (only when explicitly granted overtime past 18:00):
#   bash scripts/server_guard.sh --ignore-window -- <command...>
# ==============================================================================
set -euo pipefail

ALLOWED_DIR="${HOME}/workspaces/difdl_ds/DIFDL"
STOP_HOUR=18
MAX_USED_MIB=2000
IGNORE_WINDOW=0
ALLOW_ANY_DIR=0
FORCE_GPU=0
CHECK_ONLY=0
CMD=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --check) CHECK_ONLY=1; shift ;;
        --stop-at-hour) STOP_HOUR="$2"; shift 2 ;;
        --max-used-mib) MAX_USED_MIB="$2"; shift 2 ;;
        --ignore-window) IGNORE_WINDOW=1; shift ;;
        --allow-dir) ALLOW_ANY_DIR=1; shift ;;
        --force-gpu) FORCE_GPU=1; shift ;;
        --) shift; CMD=("$@"); break ;;
        -h|--help)
            sed -n '2,23p' "$0"
            exit 0
            ;;
        *)
            echo "[GUARD][ERROR] Unknown argument: $1 (use '-- <command>' to wrap a command)"
            exit 1
            ;;
    esac
done

echo "======================================================================"
echo " DIFDL Server Guard (RTX 5060 Ti — Shared Policy Check)"
echo "======================================================================"

# 1. Directory check
CUR_DIR="$(pwd -P)"
ALLOWED_REAL="$(realpath -m "${ALLOWED_DIR}")"
if [ "${ALLOW_ANY_DIR}" -eq 0 ]; then
    if [[ "${CUR_DIR}" != "${ALLOWED_REAL}" && "${CUR_DIR}" != "${ALLOWED_REAL}/"* ]]; then
        echo "[GUARD][BLOCKED] Current dir is: ${CUR_DIR}"
        echo "                 Allowed dir is: ${ALLOWED_DIR}"
        echo "                 Run: cd ~/workspaces/difdl_ds/DIFDL"
        exit 1
    fi
fi
echo "[OK] Working directory: ${CUR_DIR}"

# 2. Time window check (00:00 - 18:00)
NOW_H="$(date +%H)"
NOW_HM="$(date +%H:%M)"
if [ "${IGNORE_WINDOW}" -eq 0 ] && [ "$((10#${NOW_H}))" -ge "${STOP_HOUR}" ]; then
    if [ -t 0 ]; then
        read -r -p "[GUARD][WINDOW] Current time is ${NOW_HM} (>= ${STOP_HOUR}:00). Do you have overtime permission? [y/N]: " ans
        case "${ans}" in
            y|Y|yes|YES)
                echo "[OK] Overtime permission confirmed for this session."
                ;;
            *)
                echo "[GUARD][BLOCKED] Outside allowed server window (00:00-${STOP_HOUR}:00)."
                exit 1
                ;;
        esac
    else
        echo "[GUARD][BLOCKED] Current time is ${NOW_HM} (>= ${STOP_HOUR}:00). Allowed window: 00:00-${STOP_HOUR}:00."
        echo "                 Pass --ignore-window only if overtime was granted."
        exit 1
    fi
else
    echo "[OK] Server time window: ${NOW_HM} (window 00:00-${STOP_HOUR}:00)"
fi

# 3. Conda-only policy (block pip in wrapped commands)
if [ "${#CMD[@]}" -gt 0 ]; then
    CMD_STR=" ${CMD[*]} "
    if [[ "${CMD_STR}" =~ (^|[[:space:]])(pip|pip3)([[:space:]]|$) ]] || [[ "${CMD_STR}" =~ -m[[:space:]]+pip([[:space:]]|$) ]]; then
        echo "[GUARD][BLOCKED] 'pip' is forbidden on this server!"
        echo "                 Use Conda only (e.g., conda activate / conda install) to protect cu128/sm_120 env."
        exit 1
    fi
    echo "[OK] Conda-only policy check passed (no pip)."
fi

# 4. GPU & active tasks pre-flight check
echo "--- Active GPU Status (nvidia-smi) ---"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv
    echo "--- Active GPU Compute Processes ---"
    COMPUTE_PROCS="$(nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader 2>/dev/null || true)"
    if [ -n "${COMPUTE_PROCS}" ]; then
        echo "${COMPUTE_PROCS}"
        MAX_PROC_MIB="$(echo "${COMPUTE_PROCS}" | awk -F',' '{gsub(/[^0-9]/, "", $3); if ($3+0 > m) m=$3+0} END {print m+0}')"
        if [ "${FORCE_GPU}" -eq 0 ] && [ "${MAX_PROC_MIB}" -ge "${MAX_USED_MIB}" ]; then
            echo "[GUARD][BLOCKED] Another GPU compute process is using ${MAX_PROC_MIB} MiB (>= ${MAX_USED_MIB} MiB)."
            echo "                 Wait for it to finish or verify with your teammate before running (pass --force-gpu to override)."
            exit 1
        fi
    else
        echo "(none — GPU compute is free)"
    fi
else
    echo "[WARN] nvidia-smi not found on this machine."
fi

echo "--- Active Python / Training Tasks ---"
ps -eo pid,user,pcpu,pmem,etime,args | grep -E "python|run_moc|seg_char|gen_" | grep -v grep | head -n 15 || echo "(none)"

if [ "${CHECK_ONLY}" -eq 1 ] || [ "${#CMD[@]}" -eq 0 ]; then
    echo "======================================================================"
    echo "[OK] All server pre-flight checks PASSED."
    exit 0
fi

echo "======================================================================"
echo "[RUN] Executing: ${CMD[*]}"
exec "${CMD[@]}"
