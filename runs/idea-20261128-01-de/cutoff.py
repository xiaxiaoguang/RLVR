"""Independent process-group deadline for one arm.

The parent starts this file with start_new_session, so this PID is the PGID
recorded by the supervisor and matched to CUDA processes. Descendants stay in
this group. SIGTERM is ignored here only; the child resets it to the default
so the worker does not inherit the ignore across exec.
"""
import ctypes
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def note(message):
    """Logging must not be able to skip or preempt a deadline signal."""
    try:
        sys.stderr.write(message)
        sys.stderr.flush()
    except OSError:
        pass


def finish(status):
    # Py_FinalizeEx replaces the status with 120 when stderr cannot be flushed,
    # which is exactly the full-log failure this guardian has to survive.
    os._exit(status)


def fail(status, message):
    note(message + "\n")
    finish(status)


def parse_seconds(token):
    if not token.endswith("s") or token.endswith("ms"):
        fail(125, f"cutoff duration must be seconds, got {token}")
    try:
        value = float(token[:-1])
    except ValueError:
        fail(125, f"cutoff duration must be seconds, got {token}")
    if not value > 0:
        fail(125, f"cutoff duration must be positive, got {token}")
    return value


def become_subreaper():
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:
        fail(125, f"cutoff prctl subreaper failed: {os.strerror(ctypes.get_errno())}")


def members(pgid):
    me = os.getpid()
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        pid = int(entry.name)
        if pid == me:
            continue
        try:
            if os.getpgid(pid) != pgid:
                continue
            state = entry.joinpath("stat").read_text().rsplit(") ", 1)[1][0]
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if state != "Z":
            found.append(pid)
    return found


def signal_others(pgid, sig):
    for pid in members(pgid):
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass


def reap(proc):
    if proc.poll() is None:
        try:
            proc.wait(timeout=0.05)
        except subprocess.TimeoutExpired:
            pass
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def wait_clear(proc, pgid, grace):
    deadline = time.monotonic() + grace
    while True:
        reap(proc)
        if not members(pgid):
            return True
        if time.monotonic() >= deadline:
            reap(proc)
            return not members(pgid)
        time.sleep(0.02)


def child_status(proc):
    code = proc.wait(timeout=1)
    if code < 0:
        return 128 + (-code)
    return code


def reset_child_signals():
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    if hasattr(signal, "SIGXFSZ"):
        signal.signal(signal.SIGXFSZ, signal.SIG_DFL)


def main(argv):
    if len(argv) < 4 or not argv[1].startswith("--signal=") or not argv[2].startswith("--kill-after="):
        fail(125, "usage: cutoff.py --signal=TERM --kill-after=5s DURATION command...")
    sig_name = argv[1].split("=", 1)[1]
    try:
        term = getattr(signal, "SIG" + sig_name)
    except AttributeError:
        fail(125, f"unknown cutoff signal {sig_name}")
    kill_after = parse_seconds(argv[2].split("=", 1)[1])
    seconds = parse_seconds(argv[3])
    command = argv[4:]
    if not command:
        fail(125, "cutoff missing command")
    if os.getpid() != os.getpgrp():
        fail(125, "cutoff must be the process-group leader")
    become_subreaper()
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    # RLIMIT_FSIZE delivers SIGXFSZ. Ignoring it here keeps a full log from killing
    # the guardian before the group is signalled. The child restores the default.
    if hasattr(signal, "SIGXFSZ"):
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    note(
        f"cutoff leader pid={os.getpid()} pgid={os.getpgrp()} duration_s={seconds:.3f} "
        f"kill_after_s={kill_after:.3f} mono={time.monotonic():.6f}\n"
    )
    try:
        proc = subprocess.Popen(command, preexec_fn=reset_child_signals)
    except FileNotFoundError:
        finish(127)
    except OSError as exc:
        fail(126, f"cutoff could not start command: {exc}")
    pgid = os.getpgrp()
    deadline = time.monotonic() + seconds
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.02)
    if proc.poll() is not None:
        status = child_status(proc)
        signal_others(pgid, term)
        if not wait_clear(proc, pgid, kill_after):
            signal_others(pgid, signal.SIGKILL)
            wait_clear(proc, pgid, 1)
        if members(pgid):
            finish(137)
        finish(status)
    signal_others(pgid, term)
    note(f"cutoff term mono={time.monotonic():.6f} live={members(pgid)}\n")
    if wait_clear(proc, pgid, kill_after):
        finish(124)
    signal_others(pgid, signal.SIGKILL)
    note(f"cutoff kill mono={time.monotonic():.6f} live={members(pgid)}\n")
    wait_clear(proc, pgid, 1)
    finish(137)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
