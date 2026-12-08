#!/usr/bin/env python3
"""Pure-stdlib FIFO GPU task queue for the shared RTX 5060 Ti server (Zang & Quag).

Enforces all policies in docs/SERVER_RULES.md (zero external dependencies, no pip):
  1. Strict directory lock: submit/start/worker only run inside ~/workspaces/difdl_ds/DIFDL
  2. Conda-only policy    : blocks pip / pip3 / python -m pip commands
  3. GPU idle gate        : waits until nvidia-smi compute VRAM < 2000 MiB before starting a job
  4. Daily time window    : 00:00 - 18:00 (pauses pending jobs after 18:00 unless --allow-overtime)
  5. Safe runtime env     : sets TMPDIR=/dev/shm, OMP_NUM_THREADS=1; handles --pass-env secrets
                            in chmod-0600 temp files deleted immediately after job completion

Examples:
  cd ~/workspaces/difdl_ds/DIFDL
  python scripts/gpu_queue.py submit --owner zang --name test4 --pass-env GEMINI_API_KEY -- \\
      bash scripts/build_all_4_testsets.sh --step all --refresh-td2 --comm-providers gemini:30
  python scripts/gpu_queue.py start
  python scripts/gpu_queue.py status
  python scripts/gpu_queue.py logs 0001 -f
  python scripts/gpu_queue.py cancel 0002
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_ALLOWED_DIR = (Path.home() / "workspaces" / "difdl_ds" / "DIFDL").resolve()
PIP_CMD_RE = re.compile(r"(?:^|[\s;|&(/])(?:pip|pip3(?:\.\d+)?)\b|\s-m\s+pip\b")
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def now_str() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def resolve_allowed_dir(raw: Path | None) -> Path:
    return (raw if raw is not None else DEFAULT_ALLOWED_DIR).resolve()


def resolve_queue_dir(raw: Path | None, allowed_dir: Path) -> Path:
    if raw is not None:
        return raw.resolve()
    env_dir = os.environ.get("DIFDL_QUEUE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).resolve()
    return (allowed_dir.parent / ".gpu_queue").resolve()


def ensure_allowed_cwd(allowed_dir: Path) -> Path:
    cur = Path.cwd().resolve()
    if not cur.is_relative_to(allowed_dir):
        raise SystemExit(
            f"[QUEUE][BLOCKED] Current directory '{cur}' is outside allowed dir '{allowed_dir}'.\n"
            f"                 Run: cd {allowed_dir}"
        )
    return cur


def check_no_pip(cmd: list[str]) -> None:
    if not cmd:
        raise SystemExit("[QUEUE][ERROR] Empty command after '--'.")
    for i, tok in enumerate(cmd):
        base = Path(tok).name
        if re.fullmatch(r"pip|pip3(?:\.\d+)?", base):
            raise SystemExit(
                f"[QUEUE][BLOCKED] 'pip' is forbidden on this server (found '{tok}'). "
                "Use Conda only."
            )
        if tok == "-m" and i + 1 < len(cmd) and re.fullmatch(r"pip|pip3(?:\.\d+)?", cmd[i + 1]):
            raise SystemExit(
                "[QUEUE][BLOCKED] 'python -m pip' is forbidden on this server. Use Conda only."
            )
    joined = " ".join(cmd)
    if PIP_CMD_RE.search(joined):
        raise SystemExit(
            "[QUEUE][BLOCKED] Detected 'pip' inside command. Use Conda only."
        )


def init_queue_layout(queue_dir: Path) -> dict[str, Path]:
    paths = {
        "root": queue_dir,
        "queue": queue_dir / "queue.json",
        "lock": queue_dir / "queue.lock",
        "pid": queue_dir / "worker.pid",
        "wlock": queue_dir / "worker.lock",
        "stop": queue_dir / "worker.stop",
        "wlog": queue_dir / "worker.log",
        "logs": queue_dir / "logs",
        "env": queue_dir / "env",
    }
    queue_dir.mkdir(parents=True, exist_ok=True)
    paths["logs"].mkdir(parents=True, exist_ok=True)
    paths["env"].mkdir(parents=True, exist_ok=True)
    return paths


@contextlib.contextmanager
def queue_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def load_state(queue_path: Path) -> dict[str, Any]:
    if not queue_path.is_file():
        return {"next_id": 1, "jobs": []}
    return json.loads(queue_path.read_text(encoding="utf-8"))


def save_state(queue_path: Path, state: dict[str, Any]) -> None:
    tmp = queue_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, queue_path)


def is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def read_worker_pid(pid_path: Path) -> int | None:
    if not pid_path.is_file():
        return None
    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
    except ValueError:
        return None
    if is_pid_alive(pid):
        return pid
    return None


def query_gpu_status() -> tuple[str, int, list[str]]:
    """Return (summary_line, max_compute_proc_mib, compute_lines)."""
    if not shutil.which("nvidia-smi"):
        return ("nvidia-smi not found", 0, [])
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        gpu_line = " | ".join(ln.strip() for ln in res.stdout.splitlines() if ln.strip()) or "no GPU"
    except Exception as exc:
        return (f"nvidia-smi error: {exc}", 0, [])

    try:
        cres = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_gpu_memory",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        procs = [ln.strip() for ln in cres.stdout.splitlines() if ln.strip()]
    except Exception:
        procs = []

    max_mib = 0
    for ln in procs:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 3:
            digits = re.sub(r"[^0-9]", "", parts[2])
            if digits:
                max_mib = max(max_mib, int(digits))
    return (gpu_line, max_mib, procs)


def in_window(stop_at_hour: int) -> bool:
    if stop_at_hour <= 0 or stop_at_hour >= 24:
        return stop_at_hour >= 24
    return datetime.datetime.now().hour < stop_at_hour


def safe_job_name(name: str) -> str:
    cleaned = SAFE_NAME_RE.sub("_", name.strip()).strip("_")
    return cleaned[:48] or "job"


def cmd_submit(args) -> None:
    allowed_dir = resolve_allowed_dir(args.allowed_dir)
    cwd = ensure_allowed_cwd(allowed_dir)
    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    check_no_pip(cmd)

    secret_vars: dict[str, str] = {}
    for var in args.pass_env or []:
        val = os.environ.get(var)
        if val is None or val == "":
            raise SystemExit(
                f"[QUEUE][ERROR] Environment variable '{var}' requested via --pass-env is not set or empty."
            )
        secret_vars[var] = val

    qdir = resolve_queue_dir(args.queue_dir, allowed_dir)
    paths = init_queue_layout(qdir)

    with queue_lock(paths["lock"]):
        state = load_state(paths["queue"])
        jid_num = int(state.get("next_id", 1))
        jid = f"{jid_num:04d}"
        state["next_id"] = jid_num + 1

        sname = safe_job_name(args.name)
        log_file = paths["logs"] / f"{jid}_{sname}.log"

        if secret_vars:
            env_file = paths["env"] / f"{jid}.json"
            env_file.write_text(json.dumps(secret_vars), encoding="utf-8")
            os.chmod(env_file, 0o600)

        owner = (args.owner or os.environ.get("USER") or "unknown").strip()
        job = {
            "id": jid,
            "owner": owner,
            "name": sname,
            "cmd": cmd,
            "cwd": str(cwd),
            "status": "pending",
            "allow_overtime": bool(args.allow_overtime),
            "env_keys": sorted(secret_vars.keys()),
            "created_at": now_str(),
            "started_at": None,
            "finished_at": None,
            "exit_code": None,
            "pid": None,
            "log_file": str(log_file),
        }
        state["jobs"].append(job)
        save_state(paths["queue"], state)

    print(f"[QUEUE] Submitted job {jid} ({sname}) by {owner}")
    print(f"        cwd : {cwd}")
    print(f"        cmd : {' '.join(cmd)}")
    print(f"        log : {log_file}")
    if read_worker_pid(paths["pid"]) is None:
        print("[INFO] Worker is currently STOPPED. Start it with: python scripts/gpu_queue.py start")


def cmd_start(args) -> None:
    allowed_dir = resolve_allowed_dir(args.allowed_dir)
    ensure_allowed_cwd(allowed_dir)
    qdir = resolve_queue_dir(args.queue_dir, allowed_dir)
    paths = init_queue_layout(qdir)

    existing_pid = read_worker_pid(paths["pid"])
    if existing_pid is not None:
        raise SystemExit(f"[QUEUE][ERROR] Worker is already running (PID {existing_pid}).")

    if paths["stop"].exists():
        paths["stop"].unlink()

    worker_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "_worker",
        "--allowed-dir",
        str(allowed_dir),
        "--queue-dir",
        str(qdir),
        "--poll-sec",
        str(args.poll_sec),
        "--stop-at-hour",
        str(args.stop_at_hour),
        "--max-used-mib",
        str(args.max_used_mib),
    ]
    if args.hard_stop_18:
        worker_cmd.append("--hard-stop-18")
    if args.skip_gpu_check:
        worker_cmd.append("--skip-gpu-check")

    with open(paths["wlog"], "a", encoding="utf-8") as wlog_f:
        proc = subprocess.Popen(
            worker_cmd,
            cwd=str(allowed_dir),
            stdin=subprocess.DEVNULL,
            stdout=wlog_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )

    # Wait briefly to verify worker acquired lock and wrote PID
    time.sleep(0.3)
    if not is_pid_alive(proc.pid):
        raise SystemExit(f"[QUEUE][ERROR] Worker exited immediately. Check {paths['wlog']}")

    print(f"[QUEUE] Worker started (PID {proc.pid})")
    print(f"        allowed_dir : {allowed_dir}")
    print(f"        queue_dir   : {qdir}")
    print(f"        worker_log  : {paths['wlog']}")


def _append_worker_log(msg: str) -> None:
    print(f"[{now_str()}] {msg}", flush=True)


def _delete_secret_env(paths: dict[str, Path], jid: str) -> None:
    env_file = paths["env"] / f"{jid}.json"
    if env_file.exists():
        env_file.unlink()


def _run_job(
    job: dict[str, Any],
    paths: dict[str, Path],
    allowed_dir: Path,
    stop_at_hour: int,
    hard_stop_18: bool,
) -> tuple[str, int | None]:
    jid = job["id"]
    job_cwd = Path(job["cwd"]).resolve()
    if not job_cwd.is_relative_to(allowed_dir):
        _append_worker_log(f"Job {jid} rejected: cwd {job_cwd} outside {allowed_dir}")
        return ("failed", 126)

    try:
        check_no_pip(job["cmd"])
    except SystemExit as exc:
        _append_worker_log(f"Job {jid} blocked by no-pip policy: {exc}")
        return ("failed", 126)

    env = os.environ.copy()
    env["TMPDIR"] = "/dev/shm"
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["DIFDL_QUEUE_WORKER"] = "1"

    env_file = paths["env"] / f"{jid}.json"
    if env_file.is_file():
        try:
            secrets = json.loads(env_file.read_text(encoding="utf-8"))
            for k, v in secrets.items():
                env[str(k)] = str(v)
        except Exception as exc:
            _append_worker_log(f"Job {jid} failed to load secret env: {exc}")
            _delete_secret_env(paths, jid)
            return ("failed", 1)

    log_path = Path(job["log_file"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    _append_worker_log(f"Starting job {jid} ({job['name']}) by {job['owner']}")

    proc = None
    try:
        with open(log_path, "a", encoding="utf-8") as jf:
            jf.write(f"=== Job {jid} ({job['name']}) started at {now_str()} in {job_cwd} ===\n")
            jf.flush()
            proc = subprocess.Popen(
                job["cmd"],
                cwd=str(job_cwd),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=jf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
            with queue_lock(paths["lock"]):
                st = load_state(paths["queue"])
                for item in st["jobs"]:
                    if item["id"] == jid:
                        item["pid"] = proc.pid
                        break
                save_state(paths["queue"], st)

            while True:
                rc = proc.poll()
                if rc is not None:
                    jf.write(f"\n=== Job {jid} finished at {now_str()} (exit={rc}) ===\n")
                    return ("done" if rc == 0 else "failed", int(rc))

                if hard_stop_18 and not job.get("allow_overtime") and not in_window(stop_at_hour):
                    _append_worker_log(f"Job {jid} hit {stop_at_hour:02d}:00 hard-stop; sending SIGTERM.")
                    jf.write(f"\n=== Hard-stop at {now_str()} (>= {stop_at_hour:02d}:00) ===\n")
                    jf.flush()
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        rc = proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        rc = proc.wait()
                    return ("stopped_window", int(rc))

                time.sleep(1.0)
    finally:
        _delete_secret_env(paths, jid)


def cmd_worker(args) -> None:
    allowed_dir = resolve_allowed_dir(args.allowed_dir)
    ensure_allowed_cwd(allowed_dir)
    qdir = resolve_queue_dir(args.queue_dir, allowed_dir)
    paths = init_queue_layout(qdir)

    lock_f = open(paths["wlock"], "a+", encoding="utf-8")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("[QUEUE][ERROR] Another worker instance holds worker.lock.")

    paths["pid"].write_text(str(os.getpid()), encoding="utf-8")
    stop_requested = False

    def _on_sig(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        _append_worker_log(f"Received signal {signum}; will stop when idle.")

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    _append_worker_log(
        f"Worker online (PID {os.getpid()}, allowed_dir={allowed_dir}, "
        f"stop_at_hour={args.stop_at_hour}, max_used_mib={args.max_used_mib})"
    )

    try:
        while not stop_requested and not paths["stop"].exists():
            next_job = None
            has_pending = False
            window_ok = in_window(args.stop_at_hour)
            with queue_lock(paths["lock"]):
                st = load_state(paths["queue"])
                for item in st["jobs"]:
                    if item["status"] == "pending":
                        has_pending = True
                        if window_ok or item.get("allow_overtime"):
                            next_job = item
                            break

            if not has_pending:
                time.sleep(args.poll_sec)
                continue

            if next_job is None:
                _append_worker_log(
                    f"Pending jobs paused outside 00:00-{args.stop_at_hour:02d}:00 window; sleeping {args.poll_sec}s"
                )
                time.sleep(args.poll_sec)
                continue

            if not args.skip_gpu_check:
                _, max_mib, procs = query_gpu_status()
                if max_mib >= args.max_used_mib:
                    _append_worker_log(
                        f"GPU busy ({max_mib} MiB >= {args.max_used_mib} MiB, {len(procs)} proc); waiting {args.poll_sec}s"
                    )
                    time.sleep(args.poll_sec)
                    continue

            # Claim job atomically
            claimed = None
            with queue_lock(paths["lock"]):
                st = load_state(paths["queue"])
                for item in st["jobs"]:
                    if item["id"] == next_job["id"] and item["status"] == "pending":
                        item["status"] = "running"
                        item["started_at"] = now_str()
                        claimed = dict(item)
                        break
                save_state(paths["queue"], st)

            if claimed is None:
                continue

            final_status, exit_code = _run_job(
                claimed, paths, allowed_dir, args.stop_at_hour, args.hard_stop_18
            )

            with queue_lock(paths["lock"]):
                st = load_state(paths["queue"])
                for item in st["jobs"]:
                    if item["id"] == claimed["id"]:
                        # Preserve cancelled status if user explicitly killed running job
                        if item["status"] != "cancelled":
                            item["status"] = final_status
                        item["exit_code"] = exit_code
                        item["finished_at"] = now_str()
                        item["pid"] = None
                        break
                save_state(paths["queue"], st)
            _append_worker_log(f"Finished job {claimed['id']} -> {final_status} (exit={exit_code})")
    finally:
        if paths["stop"].exists():
            paths["stop"].unlink(missing_ok=True)
        paths["pid"].unlink(missing_ok=True)
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        lock_f.close()
        _append_worker_log("Worker exited cleanly.")


def cmd_status(args) -> None:
    allowed_dir = resolve_allowed_dir(args.allowed_dir)
    qdir = resolve_queue_dir(args.queue_dir, allowed_dir)
    paths = init_queue_layout(qdir)

    pid = read_worker_pid(paths["pid"])
    worker_state = f"RUNNING (PID {pid})" if pid is not None else "STOPPED"
    hm = datetime.datetime.now().strftime("%H:%M")
    win_state = "OK" if in_window(args.stop_at_hour) else "OUTSIDE_WINDOW (overtime needed)"
    gpu_line, _, procs = query_gpu_status()

    with queue_lock(paths["lock"]):
        st = load_state(paths["queue"])

    print(f"Worker : {worker_state} | Window ({hm}, 00:00-{args.stop_at_hour:02d}:00): {win_state}")
    print(f"GPU    : {gpu_line} | Compute Procs: {len(procs)}")
    print(f"Dir    : {allowed_dir} | Queue: {qdir}")
    print("-" * 100)
    print(f"{'ID':<6}{'OWNER':<10}{'STATUS':<16}{'NAME':<22}{'EXIT':<6}{'STARTED':<20}{'LOG'}")
    print("-" * 100)
    jobs = st.get("jobs", [])
    if not jobs:
        print("(queue is empty)")
        return
    for j in jobs:
        ec = "-" if j.get("exit_code") is None else str(j["exit_code"])
        sa = j.get("started_at") or "-"
        print(
            f"{j['id']:<6}{j['owner']:<10}{j['status']:<16}{j['name']:<22}"
            f"{ec:<6}{sa:<20}{j['log_file']}"
        )


def cmd_logs(args) -> None:
    allowed_dir = resolve_allowed_dir(args.allowed_dir)
    qdir = resolve_queue_dir(args.queue_dir, allowed_dir)
    paths = init_queue_layout(qdir)

    with queue_lock(paths["lock"]):
        st = load_state(paths["queue"])
    target = next((j for j in st["jobs"] if j["id"] == args.job_id), None)
    if target is None:
        raise SystemExit(f"[QUEUE][ERROR] Job ID '{args.job_id}' not found.")

    log_path = Path(target["log_file"])
    if not log_path.is_file():
        print(f"(log file not created yet: {log_path})")
        return

    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for ln in lines[-args.tail :]:
        print(ln)

    if args.follow:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            f.seek(0, os.SEEK_END)
            try:
                while True:
                    chunk = f.readline()
                    if chunk:
                        print(chunk, end="", flush=True)
                    else:
                        time.sleep(0.5)
            except KeyboardInterrupt:
                pass


def cmd_cancel(args) -> None:
    allowed_dir = resolve_allowed_dir(args.allowed_dir)
    qdir = resolve_queue_dir(args.queue_dir, allowed_dir)
    paths = init_queue_layout(qdir)

    with queue_lock(paths["lock"]):
        st = load_state(paths["queue"])
        target = next((j for j in st["jobs"] if j["id"] == args.job_id), None)
        if target is None:
            raise SystemExit(f"[QUEUE][ERROR] Job ID '{args.job_id}' not found.")

        status = target["status"]
        if status == "pending":
            target["status"] = "cancelled"
            target["finished_at"] = now_str()
            save_state(paths["queue"], st)
            _delete_secret_env(paths, args.job_id)
            print(f"[QUEUE] Cancelled pending job {args.job_id} ({target['name']}).")
            return

        if status == "running":
            if not args.kill_running:
                raise SystemExit(
                    f"[QUEUE][BLOCKED] Job {args.job_id} ({target['owner']}: {target['name']}) is currently RUNNING.\n"
                    f"                 Pass --kill-running only if you are sure you want to terminate it."
                )
            pid = target.get("pid")
            if pid and is_pid_alive(int(pid)):
                try:
                    os.killpg(int(pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
            target["status"] = "cancelled"
            target["finished_at"] = now_str()
            save_state(paths["queue"], st)
            _delete_secret_env(paths, args.job_id)
            print(f"[QUEUE] Sent SIGTERM to running job {args.job_id} (PID {pid}).")
            return

        raise SystemExit(f"[QUEUE][INFO] Job {args.job_id} is already '{status}'.")


def cmd_stop(args) -> None:
    allowed_dir = resolve_allowed_dir(args.allowed_dir)
    qdir = resolve_queue_dir(args.queue_dir, allowed_dir)
    paths = init_queue_layout(qdir)

    pid = read_worker_pid(paths["pid"])
    if pid is None:
        print("[QUEUE] Worker is already stopped.")
        return

    paths["stop"].write_text(now_str(), encoding="utf-8")
    if args.now:
        with queue_lock(paths["lock"]):
            st = load_state(paths["queue"])
            has_running = any(j["status"] == "running" for j in st["jobs"])
        if not has_running:
            os.kill(pid, signal.SIGTERM)
            print(f"[QUEUE] Sent SIGTERM to idle worker (PID {pid}).")
            return
    print(f"[QUEUE] Requested worker (PID {pid}) to stop cleanly when idle.")


def cmd_clear(args) -> None:
    allowed_dir = resolve_allowed_dir(args.allowed_dir)
    qdir = resolve_queue_dir(args.queue_dir, allowed_dir)
    paths = init_queue_layout(qdir)

    with queue_lock(paths["lock"]):
        st = load_state(paths["queue"])
        before = len(st["jobs"])
        kept = [j for j in st["jobs"] if j["status"] in ("pending", "running")]
        removed = before - len(kept)
        st["jobs"] = kept
        save_state(paths["queue"], st)
    print(f"[QUEUE] Cleared {removed} finished/cancelled entries ({len(kept)} active kept).")


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--allowed-dir",
        type=Path,
        default=None,
        help=f"Allowed working directory root (default: {DEFAULT_ALLOWED_DIR})",
    )
    common.add_argument(
        "--queue-dir",
        type=Path,
        default=None,
        help="Queue state directory (default: <allowed-dir>/../.gpu_queue)",
    )

    ap = argparse.ArgumentParser(description="FIFO GPU Task Queue for shared RTX 5060 Ti server")
    sub = ap.add_subparsers(dest="subcmd", required=True)

    p_sub = sub.add_parser("submit", parents=[common], help="Submit a new job to the FIFO queue")
    p_sub.add_argument("--owner", default=None, help="Owner name (default: $USER)")
    p_sub.add_argument("--name", default="job", help="Short descriptive job name")
    p_sub.add_argument("--allow-overtime", action="store_true", help="Allow starting past 18:00")
    p_sub.add_argument("--pass-env", nargs="+", default=[], help="Secret env vars to pass via chmod-0600 file")
    p_sub.add_argument("cmd", nargs=argparse.REMAINDER, help="Command after '--'")

    p_start = sub.add_parser("start", parents=[common], help="Start background FIFO worker daemon")
    p_start.add_argument("--poll-sec", type=float, default=30.0)
    p_start.add_argument("--stop-at-hour", type=int, default=18)
    p_start.add_argument("--max-used-mib", type=int, default=2000)
    p_start.add_argument("--hard-stop-18", action="store_true", help="Send SIGTERM to running job at stop-at-hour")
    p_start.add_argument("--skip-gpu-check", action="store_true", help="Skip nvidia-smi check (CPU tests only)")

    p_w = sub.add_parser("_worker", parents=[common], help=argparse.SUPPRESS)
    p_w.add_argument("--poll-sec", type=float, default=30.0)
    p_w.add_argument("--stop-at-hour", type=int, default=18)
    p_w.add_argument("--max-used-mib", type=int, default=2000)
    p_w.add_argument("--hard-stop-18", action="store_true")
    p_w.add_argument("--skip-gpu-check", action="store_true")

    p_st = sub.add_parser("status", aliases=["ls"], parents=[common], help="Show worker, GPU, and queue status")
    p_st.add_argument("--stop-at-hour", type=int, default=18)

    p_lg = sub.add_parser("logs", parents=[common], help="Inspect job log output")
    p_lg.add_argument("job_id")
    p_lg.add_argument("--tail", type=int, default=40)
    p_lg.add_argument("-f", "--follow", action="store_true")

    p_cn = sub.add_parser("cancel", parents=[common], help="Cancel a pending job (or kill running with flag)")
    p_cn.add_argument("job_id")
    p_cn.add_argument("--kill-running", action="store_true")

    p_sp = sub.add_parser("stop", parents=[common], help="Stop the worker cleanly when idle")
    p_sp.add_argument("--now", action="store_true", help="Immediately SIGTERM worker if no job is running")

    sub.add_parser("clear", parents=[common], help="Remove done/failed/cancelled history from queue")
    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()
    dispatch = {
        "submit": cmd_submit,
        "start": cmd_start,
        "_worker": cmd_worker,
        "status": cmd_status,
        "ls": cmd_status,
        "logs": cmd_logs,
        "cancel": cmd_cancel,
        "stop": cmd_stop,
        "clear": cmd_clear,
    }
    dispatch[args.subcmd](args)


if __name__ == "__main__":
    main()
