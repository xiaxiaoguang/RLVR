"""Exercise production controls with short CPU process groups and a temporary ledger."""
import json
import os
import resource
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
import time

from common import ARMS, RUN, file_id, need, read_json, write_json
from control import allocation, claim, drain, exclusive, group_members, launch, new_ledger, policy_checks


def process_rows(pgid):
    rows = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        pid = int(entry.name)
        try:
            if os.getpgid(pid) != pgid:
                continue
            fields = entry.joinpath("stat").read_text().rsplit(") ", 1)[1].split()
            cmdline = entry.joinpath("cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
            comm = entry.joinpath("comm").read_text().strip()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if fields[0] == "Z":
            continue
        rows.append({
            "pid": pid, "pgid": pgid, "ppid": int(fields[1]), "state": fields[0],
            "comm": comm, "cmdline": cmdline[:500],
        })
    return sorted(rows, key=lambda row: row["pid"])


def group_view(proc):
    return {"mono": time.monotonic(), "unix": time.time(), "members": process_rows(proc.pid)}


def save_failure(detail, evidence, pgids):
    attempt = 3
    while (RUN / f"control-attempt{attempt}.log").exists():
        attempt += 1
    path = RUN / f"control-attempt{attempt}.log"
    text = detail + "\n" + json.dumps(evidence, indent=2) + "\n"
    for arm, pgid in pgids.items():
        text += f"\n# ps group {arm} pgid={pgid}\n"
        try:
            text += subprocess.check_output(
                ["ps", "-o", "pid,ppid,pgid,sid,stat,cmd", "-g", str(pgid)], text=True, stderr=subprocess.STDOUT,
            )
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            text += f"ps failed: {exc}\n"
    path.write_text(text)
    return path


IGNORER = ("import signal,subprocess,sys,time;"
           "signal.signal(signal.SIGTERM,signal.SIG_IGN);"
           "subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']);"
           "time.sleep(60)")


def publish(path, obj):
    staging = path.with_suffix(path.suffix + ".tmp")
    staging.write_text(json.dumps(obj))
    os.replace(staging, path)


def load_published(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def process_state(pid):
    try:
        text = Path(f"/proc/{pid}/status").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return None
    fields = {}
    for line in text.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            fields[key] = value.strip()
    return fields["State"].split()[0]


def log_limit_supervisor(directory):
    """Launch both groups under a 96-byte log quota, then wait without signalling."""
    directory = Path(directory)
    cmd = [sys.executable, "-c", IGNORER]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    cutoff = time.monotonic() + 3.0
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (96, hard))
    processes = {}
    try:
        for arm in ARMS:
            proc, _ = launch(cmd, directory, env, directory / f"loglimit-{arm}", cutoff)
            processes[arm] = proc
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    publish(directory / "loglimit-launch.json", {
        "cutoff_mono": cutoff,
        "pgids": {arm: proc.pid for arm, proc in processes.items()},
    })
    codes = {}
    try:
        for arm, proc in processes.items():
            codes[arm] = proc.wait()
    finally:
        publish(directory / "loglimit-codes.json", codes)


def log_limit_case(tmp):
    """Stopped supervisor, full log: the guardian alone must still clear both groups."""
    sup = subprocess.Popen([sys.executable, str(RUN / "test-control.py"), "--log-limit-supervisor", str(tmp)])
    pgids = {}
    try:
        launch_info = None
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            launch_info = load_published(tmp / "loglimit-launch.json")
            if launch_info:
                break
            need(sup.poll() is None, f"log-limit supervisor exited early: {sup.returncode}")
            time.sleep(0.01)
        need(launch_info is not None, "log-limit supervisor did not publish the groups")
        pgids = {arm: int(pid) for arm, pid in launch_info["pgids"].items()}
        cutoff = launch_info["cutoff_mono"]
        ready = None
        while time.monotonic() < cutoff:
            rows = {arm: process_rows(pid) for arm, pid in pgids.items()}
            if all(len(rows[arm]) >= 3 and any(
                "SIG_IGN" in member["cmdline"] and member["pid"] != pid for member in rows[arm]
            ) for arm, pid in pgids.items()):
                ready = rows
                break
            time.sleep(0.01)
        need(ready is not None and time.monotonic() < cutoff, "log-limit descendants were not ready before the deadline")
        os.kill(sup.pid, signal.SIGSTOP)
        stopped = time.monotonic() + 1
        while process_state(sup.pid) != "T" and time.monotonic() < stopped:
            time.sleep(0.01)
        need(process_state(sup.pid) == "T", "log-limit supervisor was not stopped")
        pre_mono = time.monotonic()
        pre = {arm: {"mono": pre_mono, "unix": time.time(), "members": process_rows(pid)} for arm, pid in pgids.items()}
        need(pre_mono < cutoff, "stopped supervisor was already past the deadline")
        while any(group_members(pid) for pid in pgids.values()) and time.monotonic() < cutoff + 7:
            time.sleep(0.025)
        post_mono = time.monotonic()
        post = {arm: {"mono": post_mono, "unix": time.time(), "members": process_rows(pid)} for arm, pid in pgids.items()}
        need(not any(view["members"] for view in post.values()) and post_mono <= cutoff + 7,
             f"log-limit cutoff left descendants: {post}")
        os.kill(sup.pid, signal.SIGCONT)
        code_deadline = time.monotonic() + 5
        codes = None
        while time.monotonic() < code_deadline:
            codes = load_published(tmp / "loglimit-codes.json")
            if codes and set(codes) == set(ARMS):
                break
            time.sleep(0.01)
        need(codes == {"D": 137, "E": 137}, f"log-limit exit codes: {codes}")
        logs = {}
        for arm in ARMS:
            data = (tmp / f"loglimit-{arm}").read_bytes()
            logs[arm] = {"bytes": len(data), "text": data.decode(errors="replace")}
            need(len(data) <= 96, f"{arm} log exceeded the injected size limit: {len(data)}")
        return {
            "file_size_limit_bytes": 96, "supervisor_signaled": False, "supervisor_stopped": True,
            "supervisor_state": "T", "observation_limit_seconds": 7, "cutoff_mono": cutoff,
            "pre_mono": pre_mono, "post_mono": post_mono, "finished_seconds_after_cutoff": post_mono - cutoff,
            "exit_codes": codes, "log_bytes": {arm: item["bytes"] for arm, item in logs.items()},
            "logs": logs, "arms": {
                arm: {"pgid": pgids[arm], "pre": pre[arm], "post": post[arm]} for arm in ARMS
            },
        }
    finally:
        try:
            os.kill(sup.pid, signal.SIGCONT)
        except ProcessLookupError:
            pass
        for pid in pgids.values():
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if sup.poll() is None:
            sup.kill()
            sup.wait(timeout=3)


def rejected(call, error):
    try:
        call()
    except error:
        return True
    raise AssertionError(f"expected {error.__name__}")


def reacquire(path):
    with exclusive(path):
        raise AssertionError("second lock acquired")


def test():
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "control test is CPU-only")
    start = time.monotonic()
    result = policy_checks()
    with TemporaryDirectory(dir=RUN / "tmp") as temp:
        tmp = Path(temp)
        lock = tmp / "lock"
        with exclusive(lock):
            result["concurrent_lock_rejected"] = rejected(lambda: reacquire(lock), BlockingIOError)
        flag = tmp / "smoke.claimed"
        claim(flag, "fixture")
        result["durable_claim_rejected"] = rejected(lambda: claim(flag, "duplicate"), FileExistsError)
        stored = tmp / "accounting.json"
        ledger = new_ledger()
        caps = allocation(ledger, "smoke")
        ledger["attempts"]["smoke"] = {"state": "reserved", "budget_seconds": caps, "charged_seconds": caps}
        write_json(stored, ledger, replace=True)
        result["atomic_ledger_restart_rejected"] = rejected(
            lambda: allocation(read_json(stored), "formal", dict.fromkeys(ARMS, 130_000)), RuntimeError,
        )
        cmd = [sys.executable, "-c", IGNORER]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        entry = {"path": str(RUN / "cutoff.py"), **file_id(RUN / "cutoff.py"), "interpreter": sys.executable,
                 "signal": "TERM", "kill_after": "5s"}
        entry["argv_contract"] = [entry["interpreter"], entry["path"], "--signal=TERM", "--kill-after=5s"]
        result["cutoff_entry"] = entry
        normal, normal_argv = launch([sys.executable, "-c", "raise SystemExit(0)"], tmp, env,
                                      tmp / "normal", time.monotonic() + 10)
        result["normal_exit_code"] = normal.wait(timeout=5)
        result["normal_group_gone"] = not group_members(normal.pid)
        need(normal_argv[:4] == entry["argv_contract"], "normal exit used a different guardian")
        need(result["normal_exit_code"] == 0 and result["normal_group_gone"],
             f"normal exit left a group: {result['normal_exit_code']}")
        cutoff = time.monotonic() + 3.0
        processes = {}
        evidence = {"cutoff_mono": cutoff, "supervisor_signaled": False}
        try:
            try:
                argv_seen = {}
                for arm in ARMS:
                    proc, argv = launch(cmd, tmp, env, tmp / f"cutoff-{arm}", cutoff)
                    processes[arm] = proc
                    argv_seen[arm] = argv[:4]
                need(all(argv == entry["argv_contract"] for argv in argv_seen.values()),
                     f"hard cutoff launch drifted: {argv_seen}")
                time.sleep(0.5)
                pre = {arm: group_view(proc) for arm, proc in processes.items()}
                evidence["pre"] = pre
                need(all(len(view["members"]) >= 3 and view["mono"] < cutoff for view in pre.values()),
                     "both descendant groups must overlap before the deadline")
                while time.monotonic() < cutoff + 0.5:
                    time.sleep(0.01)
                mid = {arm: group_view(proc) for arm, proc in processes.items()}
                evidence["mid"] = mid
                ends = {arm: proc.wait(timeout=8) for arm, proc in processes.items()}
                left = {arm: group_members(proc.pid) for arm, proc in processes.items()}
                while any(left.values()) and time.monotonic() < cutoff + 7:
                    time.sleep(0.025)
                    left = {arm: group_members(proc.pid) for arm, proc in processes.items()}
                post_mono = time.monotonic()
                post = {arm: {"mono": post_mono, "unix": time.time(), "members": process_rows(proc.pid)}
                        for arm, proc in processes.items()}
                evidence.update(ends=ends, left=left, post=post, post_mono=post_mono)
                result["hard_deadline_exit_codes"] = ends
                result["hard_deadline_finished_seconds_after_cutoff"] = post_mono - cutoff
                need(all(v in (124, 137, -9) for v in ends.values()) and not any(left.values())
                     and post_mono <= cutoff + 7,
                     f"hard cutoff did not settle: exits={ends}, remaining_groups={left}")
                result["hard_deadline"] = {
                    "cutoff_mono": cutoff, "supervisor_signaled": False, "observation_limit_seconds": 7,
                    "kill_after_seconds": 5, "groups_overlapped": True, "pre_mono": max(v["mono"] for v in pre.values()),
                    "mid_mono": min(v["mono"] for v in mid.values()), "post_mono": post_mono,
                    "finished_seconds_after_cutoff": post_mono - cutoff,
                    "arms": {
                        arm: {"pgid": proc.pid, "exit_code": ends[arm], "pre": pre[arm], "mid": mid[arm], "post": post[arm]}
                        for arm, proc in processes.items()
                    },
                }
            except Exception as exc:
                evidence["failure_mono"] = time.monotonic()
                evidence["live"] = {arm: process_rows(proc.pid) for arm, proc in processes.items()}
                path = save_failure(f"{type(exc).__name__}: {exc}", evidence, {arm: proc.pid for arm, proc in processes.items()})
                raise RuntimeError(f"{exc} (process table saved to {path})") from exc
        finally:
            result["cutoff_groups_gone"] = all(drain(processes).values())
        proc, _ = launch(cmd, tmp, env, tmp / "interrupt", time.monotonic() + 20)
        try:
            time.sleep(0.4)
            need(len(group_members(proc.pid)) >= 3, "missing test descendant")
        finally:
            result["interrupted_group_gone"] = drain({"D": proc})["D"]
        need(all(result[k] for k in ("cutoff_groups_gone", "interrupted_group_gone")), "cleanup test failure")
        result["log_limit"] = log_limit_case(tmp)
    result.update(passed=True, cuda_used=False, wall_seconds=time.monotonic() - start)
    write_json(RUN / "control-tests.json", result)
    print(result)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--log-limit-supervisor":
        log_limit_supervisor(sys.argv[2])
    else:
        test()
