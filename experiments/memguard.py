"""Kill runaway experiment jobs before macOS runs out of memory and watchdog-panics.

On Nov 30 the Mac (16 GB) panicked twice ("watchdog timeout: no checkins from watchdogd") after
experiment processes grew past 16 GB each. Killing one job is cheaper than rebooting and losing all.

Rules, checked every POLL seconds, applied only to processes whose command line contains
"experiments/":
  - any single process over RSS_CAP_GB              -> kill its whole job
  - kernel pressure level critical (4)              -> kill the job using the most memory
  - pressure level warn (2) for WARN_SECS straight  -> kill the job using the most memory
"Job" = the topmost experiments/ ancestor of the process plus all its descendants
(pool workers, uv wrapper, driver shell), so a Pool never hangs waiting on a dead worker.

Run: nohup uv run python experiments/memguard.py >> $DATA_ROOT/experiments/memguard.log 2>&1 &
"""
from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import time

RSS_CAP_GB = float(os.environ.get("MEMGUARD_RSS_CAP_GB", "10"))  # 7 -> 10 on 2026-12-05 (user: one-off RoFormer separations peak ~7 GB)
WARN_SECS = float(os.environ.get("MEMGUARD_WARN_SECS", "120"))
POLL = 3.0
ME = os.getpid()


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def pressure() -> int:
    out = subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], capture_output=True, text=True)
    try:
        return int(out.stdout.strip())
    except ValueError:
        return 1


_libproc = ctypes.CDLL("/usr/lib/libproc.dylib")


def footprint_gb(pid: int) -> float | None:
    """phys_footprint (Activity Monitor's "Memory"): anonymous + compressed memory the process owns.
    Unlike RSS it excludes file-backed pages (np.memmap caches), which the kernel can drop freely:
    on Dec 1 an RSS cap killed the 10 GB memmap cache build while pressure was normal."""
    buf = (ctypes.c_uint64 * 40)()
    if _libproc.proc_pid_rusage(pid, 2, ctypes.byref(buf)) != 0:  # RUSAGE_INFO_V2
        return None
    return buf[9] / 2**30  # uuid (2 slots), then 7 fields, then ri_phys_footprint


def procs() -> dict[int, tuple[int, float, str]]:
    """pid -> (ppid, footprint_gb (RSS if unavailable), command)."""
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,rss=,command="], capture_output=True, text=True).stdout
    res = {}
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4:
            pid, rss = int(parts[0]), int(parts[2]) / 2**20
            fp = footprint_gb(pid)
            res[pid] = (int(parts[1]), rss if fp is None else fp, parts[3])
    return res


def is_exp(cmd: str) -> bool:
    return ("experiments/" in cmd or "bin/chartgen " in cmd) and "memguard" not in cmd


def job_tree(pid: int, ps: dict) -> tuple[int, list[int]]:
    """Topmost experiments/ ancestor of pid, and every descendant of it (itself included)."""
    root = pid
    while True:
        pp = ps.get(root, (1,))[0]
        if pp in ps and pp > 1 and is_exp(ps[pp][2]):
            root = pp
        else:
            break
    kids, frontier = [root], [root]
    while frontier:
        frontier = [p for p, (pp, _, _) in ps.items() if pp in frontier]
        kids += frontier
    return root, kids


def job_rss(root: int, ps: dict) -> float:
    return sum(ps[p][1] for p in job_tree(root, ps)[1] if p in ps)


def kill_job(pid: int, ps: dict, why: str) -> None:
    root, tree = job_tree(pid, ps)
    log(f"KILL job {root} ({ps[root][2][:160]}): {why}; {len(tree)} processes, "
        f"{job_rss(root, ps):.1f} GB total")
    for p in tree:
        try:
            os.kill(p, signal.SIGTERM)
        except ProcessLookupError:
            pass
    time.sleep(10)
    for p in tree:
        try:
            os.kill(p, signal.SIGKILL)
        except ProcessLookupError:
            pass


def main() -> None:
    log(f"memguard start: footprint cap {RSS_CAP_GB} GB, warn window {WARN_SECS}s")
    warn_since = None
    last_report = 0.0
    while True:
        ps = procs()
        # experiment processes plus all their descendants: multiprocessing Pool workers are
        # started via "python -c from multiprocessing.spawn import ..." with no script path
        exp_pids = {p for p, v in ps.items() if is_exp(v[2]) and p != ME}
        frontier = set(exp_pids)
        while frontier:
            frontier = {p for p, v in ps.items() if v[0] in frontier and p not in exp_pids}
            exp_pids |= frontier
        exp = {p: ps[p] for p in exp_pids}
        lvl = pressure()
        # 1. per-process cap
        over = [(v[1], p) for p, v in exp.items() if v[1] > RSS_CAP_GB]
        if over:
            rss, p = max(over)
            kill_job(p, ps, f"pid {p} footprint {rss:.1f} GB > cap {RSS_CAP_GB} GB")
            continue
        # 2. system pressure
        warn_since = (warn_since or time.time()) if lvl >= 2 else None
        if exp and (lvl >= 4 or (warn_since and time.time() - warn_since > WARN_SECS)):
            roots = {job_tree(p, ps)[0] for p in exp}
            worst = max(roots, key=lambda r: job_rss(r, ps))
            kill_job(worst, ps, f"memory pressure level {lvl}"
                     + (f" for {time.time() - warn_since:.0f}s" if lvl < 4 else " (critical)"))
            warn_since = None
            continue
        if time.time() - last_report > 600:
            tot = sum(v[1] for v in exp.values())
            log(f"ok: pressure {lvl}, {len(exp)} experiment processes, {tot:.1f} GB footprint total")
            last_report = time.time()
        time.sleep(POLL)


if __name__ == "__main__":
    main()
