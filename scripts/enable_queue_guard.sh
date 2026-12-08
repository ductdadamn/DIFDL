#!/usr/bin/env bash
# ==============================================================================
# Directory-Scoped Shell Guard for DIFDL Shared Server (RTX 5060 Ti)
#
# Source this file in ~/.bashrc or ~/workspaces/difdl_ds/activate_difdl.sh:
#   source ~/workspaces/difdl_ds/DIFDL/scripts/enable_queue_guard.sh
#
# Behavior:
#   - Outside ~/workspaces/difdl_ds/DIFDL : python/python3/pip/pip3 pass through normally.
#   - Inside  ~/workspaces/difdl_ds/DIFDL :
#       * pip / pip3 / python -m pip are ALWAYS blocked (use Conda only).
#       * Direct python/python3 execution is blocked unless running:
#           - scripts/gpu_queue.py (any subcommand)
#           - --check-only, -h/--help, -V/--version, -m py_compile
#           - Inside queue worker (DIFDL_QUEUE_WORKER=1) or explicit DIFDL_ALLOW_DIRECT=1
#       * Provides short queue helpers: qsub, qstat, qlog, qstart, qcancel, qstop
# ==============================================================================

DIFDL_GUARD_DIR="${DIFDL_GUARD_DIR:-${HOME}/workspaces/difdl_ds/DIFDL}"

_difdl_in_repo_dir() {
    local cur target
    cur="$(pwd -P)"
    if [ -d "${DIFDL_GUARD_DIR}" ]; then
        target="$(cd -P "${DIFDL_GUARD_DIR}" && pwd -P)"
    else
        target="${DIFDL_GUARD_DIR}"
    fi
    [[ "${cur}" == "${target}" || "${cur}" == "${target}/"* ]]
}

_difdl_py_guard() {
    local bin="$1"
    shift

    if ! _difdl_in_repo_dir || [ "${DIFDL_QUEUE_WORKER:-0}" = "1" ]; then
        command "${bin}" "$@"
        return $?
    fi

    # Always forbid `python -m pip` inside the DIFDL server workspace
    local prev=""
    local arg
    for arg in "$@"; do
        if [ "${prev}" = "-m" ] && [[ "${arg}" == pip || "${arg}" == pip3* ]]; then
            echo "[GUARD][BLOCKED] '${bin} -m ${arg}' is forbidden on this server! Use Conda only." >&2
            return 1
        fi
        prev="${arg}"
    done

    if [ "${DIFDL_ALLOW_DIRECT:-0}" = "1" ]; then
        command "${bin}" "$@"
        return $?
    fi

    # Allow safe administrative/validation flags & gpu_queue.py itself
    prev=""
    for arg in "$@"; do
        case "${arg}" in
            *gpu_queue.py|--check-only|--help|-h|--version|-V)
                command "${bin}" "$@"
                return $?
                ;;
        esac
        if [ "${prev}" = "-m" ] && [ "${arg}" = "py_compile" ]; then
            command "${bin}" "$@"
            return $?
        fi
        prev="${arg}"
    done

    echo "[GUARD][BLOCKED] Direct '${bin}' execution inside ${DIFDL_GUARD_DIR} is disabled to prevent GPU OOM." >&2
    echo "                 Submit your job to the FIFO queue instead:" >&2
    echo "                   python3 scripts/gpu_queue.py submit --owner ${USER:-user} --name job -- ${bin} $*" >&2
    echo "                 (Or short helper: qsub <job_name> ${bin} $*)" >&2
    return 1
}

_difdl_pip_guard() {
    local bin="$1"
    shift
    if _difdl_in_repo_dir; then
        echo "[GUARD][BLOCKED] '${bin}' is forbidden inside ${DIFDL_GUARD_DIR}! Use Conda only." >&2
        return 1
    fi
    command "${bin}" "$@"
}

python() { _difdl_py_guard python "$@"; }
python3() { _difdl_py_guard python3 "$@"; }
pip() { _difdl_pip_guard pip "$@"; }
pip3() { _difdl_pip_guard pip3 "$@"; }

qsub() {
    local name="${1:-}"
    if [ -z "${name}" ] || [ "$#" -lt 2 ]; then
        echo "Usage: qsub <job_name> <command...>" >&2
        return 1
    fi
    shift
    command python3 "${DIFDL_GUARD_DIR}/scripts/gpu_queue.py" submit \
        --owner "${USER:-user}" --name "${name}" -- "$@"
}

qstat() {
    command python3 "${DIFDL_GUARD_DIR}/scripts/gpu_queue.py" status "$@"
}

qlog() {
    command python3 "${DIFDL_GUARD_DIR}/scripts/gpu_queue.py" logs "$@"
}

qstart() {
    command python3 "${DIFDL_GUARD_DIR}/scripts/gpu_queue.py" start "$@"
}

qcancel() {
    command python3 "${DIFDL_GUARD_DIR}/scripts/gpu_queue.py" cancel "$@"
}

qstop() {
    command python3 "${DIFDL_GUARD_DIR}/scripts/gpu_queue.py" stop "$@"
}
