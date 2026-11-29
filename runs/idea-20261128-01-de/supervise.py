"""Run the two arms in parallel under a persistent, shared GPU-time cap."""
import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import traceback

from common import (
    ARMS, BULK, CAP, CODE, ENV, ROOT, RUN, SHUTDOWN, append_json, file_id, need, read_json,
    validate_identities, write_json,
)
from control import (
    allocation, charge_arm, claim, drain, exclusive, gpu_snapshot, launch, new_ledger, overlap,
    pgid_of, require_idle, select_cards, total_charged,
)
from forecast import estimate
from receipts import check_training


def disk_guard(mode):
    need(BULK.is_dir() and BULK.resolve() == BULK and BULK.stat().st_dev == Path("/data").stat().st_dev,
         f"unexpected data filesystem: {BULK}")
    need((RUN / "datasets").is_symlink() and (RUN / "datasets").resolve() == BULK / "datasets",
         "dataset symlink must lead to the allocated data directory")
    need((RUN / "tiny-data").is_symlink() and (RUN / "tiny-data").resolve() == BULK / "tiny-data",
         "smoke probe symlink must lead to the allocated data directory")
    report = subprocess.check_output(["df", "-h", "/", "/data"], text=True, timeout=5)
    free = {"root_bytes": shutil.disk_usage(RUN).free, "data_bytes": shutil.disk_usage(BULK).free}
    need(free["root_bytes"] >= 15 * 2**30, f"root disk under 15 GiB free:\n{report}")
    min_gib = 3 if mode == "smoke" else 12
    need(free["data_bytes"] >= min_gib * 2**30, f"data disk under {min_gib} GiB free:\n{report}")
    return {"df_h": report, "minimum_data_gib": min_gib, **free}


def cleanup_card(arm, uuid, proc):
    if proc is None:
        return {"cleanup_verified": True, "post_cleanup_nvml": None}
    group_gone = drain({arm: proc})[arm]
    until = time.monotonic() + 2
    while True:
        snap = gpu_snapshot()
        owned = [a["pid"] for a in snap["apps"] if a["uuid"] == uuid and pgid_of(a["pid"]) == proc.pid]
        # Reject a stale PID with no group while the driver still reports it.
        stale = [a["pid"] for a in snap["apps"] if a["uuid"] == uuid and pgid_of(a["pid"]) is None]
        if not (owned or stale) or time.monotonic() >= until:
            return {"cleanup_verified": group_gone and not (owned or stale), "post_cleanup_nvml": snap,
                    "remaining_owned_pids": owned, "unattributed_pids": stale}
        time.sleep(0.1)


def run_pair(mode, entry, ledger, ledger_path, inputs, initial_snapshot):
    base_mono = entry["reserved_monotonic_s"]
    statuses = entry["arms"]
    caps = entry["budget_seconds"]
    selected = entry["assignment"]
    watch = RUN / f"{mode}-watchdog.jsonl"
    procs, finished = {}, set()
    failures = []
    stopping = None
    simultaneous = []
    unattributed = dict.fromkeys(ARMS, 0)

    def interrupt(sig, frame):
        nonlocal stopping
        if stopping is None:
            stopping = signal.Signals(sig).name

    def check_interrupt():
        need(stopping is None, f"interrupted by {stopping}")

    def elapsed():
        return time.monotonic() - base_mono

    def sample(stage):
        snap = gpu_snapshot()
        owned = {arm: [] for arm in ARMS}
        conflicts = {arm: [] for arm in ARMS}
        by_uuid = {uuid: arm for arm, uuid in selected.items()}
        for app in snap["apps"]:
            arm = by_uuid.get(app["uuid"])
            if arm not in procs or arm in finished:
                continue
            pgid = pgid_of(app["pid"])
            row = {"pid": app["pid"], "pgid": pgid}
            if pgid == procs[arm].pid:
                owned[arm].append(row)
            elif pgid is not None:
                conflicts[arm].append(row)
        t = elapsed()
        both = all(owned.values())
        if both:
            simultaneous.append(t)
        append_json(watch, {"stage": stage, "elapsed_seconds": t, "at_unix": time.time(), "snapshot": snap,
                            "owned": owned, "conflicting": conflicts, "simultaneous": both})
        need(not any(conflicts.values()), f"external GPU process conflict: {conflicts}")
        for card in snap["cards"]:
            arm = by_uuid.get(card["uuid"])
            if arm not in procs or arm in finished or procs[arm].poll() is not None:
                continue
            suspect = not owned[arm] and card["used_mib"] > 16
            unattributed[arm] = unattributed[arm] + 1 if suspect else 0
            need(unattributed[arm] < 2, f"GPU memory used by unknown process: {card}")

    def finish(arm):
        proc = procs.get(arm)
        state = statuses[arm]
        try:
            state.update(cleanup_card(arm, selected[arm], proc))
        except Exception as exc:
            state.update(cleanup_verified=False, cleanup_error=f"{type(exc).__name__}: {exc}")
        state.update(ended_unix=time.time(), elapsed_seconds=elapsed(), returncode=proc.poll() if proc else None)
        if proc and "exit_observed_offset_s" not in state:
            state.update(exit_observed_offset_s=state["elapsed_seconds"])
        if not state["cleanup_verified"]:
            failures.append(f"{arm}: GPU cleanup uncertain")
        if state["elapsed_seconds"] > caps[arm]:
            failures.append(f"{arm}: observed charge interval outside deadline")
        state["charged_seconds"] = charge_arm(caps[arm], state["elapsed_seconds"], state["cleanup_verified"])
        finished.add(arm)

    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    prev_handlers = {s: signal.signal(s, interrupt) for s in signals}
    try:
        check_interrupt()
        snapshot = gpu_snapshot()
        need(select_cards(snapshot, entry["scheduler_mask"], entry["scheduler_device_order"]) == selected,
             "GPU selection changed after reserving")
        require_idle(snapshot, selected)
        entry["pre_spawn_nvml"] = snapshot
        entry["startup_nvml"] = initial_snapshot
        entry["disk"] = disk_guard(mode)
        write_json(ledger_path, ledger, replace=True)
        for arm, uuid in selected.items():
            check_interrupt()
            start = elapsed()
            deadline = base_mono + caps[arm] - SHUTDOWN
            command = ["uv", "run", "--project", str(ENV), "--frozen", "--offline", "--no-sync",
                       "python", str(RUN / "worker.py"), mode, arm, uuid]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
            proc, wrapped = launch(command, CODE, env, RUN / f"{mode}-{arm}.log", deadline)
            procs[arm] = proc
            statuses[arm].update(pgid=proc.pid, spawn_offset_s=start, spawn_unix=time.time(),
                                 cutoff_offset_s=caps[arm] - SHUTDOWN, argv=wrapped, cwd=str(CODE))
        write_json(ledger_path, ledger, replace=True)
        next_sample = 0
        while len(finished) < len(ARMS):
            check_interrupt()
            now = elapsed()
            if now >= next_sample:
                sample("running")
                next_sample = now + (2 if mode == "smoke" else 5)
            for arm, proc in procs.items():
                if arm in finished:
                    continue
                code = proc.poll()
                if code is not None:
                    statuses[arm]["exit_observed_offset_s"] = elapsed()
                    finish(arm)
                    need(code == 0, f"{arm}: worker exit {code}, see {mode}-{arm}.log")
                    need(not failures, "arm cleanup failed")
                else:
                    need(now < caps[arm] - SHUTDOWN, f"{arm}: GPU execution cutoff")
            time.sleep(0.1)
        need(len(simultaneous) >= 2, "no sampled simultaneous CUDA ownership")
    except BaseException as exc:
        failures.append(f"{type(exc).__name__}: {exc}")
        entry["traceback"] = traceback.format_exc()
    finally:
        # Shut down both remaining groups together. Never signal a process from NVML.
        pending = {a: p for a, p in procs.items() if a not in finished}
        if pending:
            try:
                drain(pending)
            except Exception as exc:
                failures.append(f"group drain: {type(exc).__name__}: {exc}")
        for arm in ARMS:
            if arm not in finished:
                finish(arm)
        entry["state"] = "cleanup_uncertain" if any(not s["cleanup_verified"] for s in statuses.values()) else "settled"
        entry["charged_seconds"] = {a: s["charged_seconds"] for a, s in statuses.items()}
        entry["charged_pair_gpu_seconds"] = sum(entry["charged_seconds"].values())
        entry["failures"] = failures
        entry["process_overlap_seconds"] = overlap([
            (s["spawn_offset_s"], s["exit_observed_offset_s"]) for s in statuses.values()
        ]) if len(procs) == len(ARMS) else 0.0
        entry["simultaneous_cuda_samples"] = len(simultaneous)
        entry["simultaneous_cuda_sample_span_seconds"] = simultaneous[-1] - simultaneous[0] if simultaneous else 0.0
        entry["settled_unix"] = time.time()
        ledger["charged_gpu_seconds"] = total_charged(ledger)
        ledger["remaining_gpu_seconds"] = CAP - ledger["charged_gpu_seconds"]
        write_json(ledger_path, ledger, replace=True)

    try:
        check_interrupt()
        if not failures:
            for arm, uuid in selected.items():
                statuses[arm]["training"] = check_training(mode, arm, inputs, uuid)
    except Exception as exc:
        failures.append(f"{type(exc).__name__}: {exc}")
        entry["traceback"] = traceback.format_exc()
    finally:
        if entry["state"] != "cleanup_uncertain":
            entry["state"] = "failed" if failures else "passed"
        entry["completed_unix"] = time.time()
        write_json(ledger_path, ledger, replace=True)
        write_json(RUN / f"{mode}-status.json", entry)
        for signum, handler in prev_handlers.items():
            signal.signal(signum, handler)
    return entry


def supervise(mode):
    ledger_path = RUN / "accounting.json"
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    order = os.environ.get("CUDA_DEVICE_ORDER")
    with exclusive(RUN / "pair.lock"), exclusive(ROOT / "runs/idea-20261121-01-real-rl/gpu.lock"):
        claim_path = RUN / f"{mode}.claimed"
        need(not claim_path.exists(), f"refusing to restart claimed {mode} run")
        ledger = read_json(ledger_path) if ledger_path.exists() else new_ledger()
        need((RUN / "smoke.claimed").exists() == ("smoke" in ledger["attempts"]), "smoke claim/ledger mismatch")
        need((RUN / "formal.claimed").exists() == ("formal" in ledger["attempts"]), "formal claim/ledger mismatch")
        inputs = validate_identities()
        if mode == "formal":
            forecast = estimate(ledger)
            need(forecast == read_json(RUN / "forecast.json"), "formal forecast changed")
            projected = {a: s["projected_seconds"] for a, s in forecast["arms"].items()}
            caps = allocation(ledger, mode, projected)
            # Validate the measured precondition with CUDA masked before requesting cards.
            subprocess.run(["bash", str(RUN / "check-build.sh")], cwd=ROOT, check=True, timeout=120)
        else:
            caps = allocation(ledger, mode)
            subprocess.run(["bash", str(RUN / "check-build.sh"), "--cpu-only"], cwd=ROOT, check=True, timeout=120)
        for path in (RUN / mode, BULK / mode, RUN / f"{mode}-status.json", RUN / f"{mode}-watchdog.jsonl",
                     *[RUN / f"{mode}-{arm}.log" for arm in ARMS]):
            need(not path.exists() and not path.is_symlink(), f"refusing to overwrite {path}")
        disk_guard(mode)
        snapshot = gpu_snapshot()
        selected = select_cards(snapshot, mask, order)
        require_idle(snapshot, selected)
        if mode == "formal":
            need(selected == ledger["attempts"]["smoke"]["assignment"], "formal cards differ from measured smoke cards")
        start = time.monotonic()
        claim(claim_path, f"{os.getpid()} {time.time()} {mode}")
        entry = {
            "mode": mode, "host": os.uname().nodename, "state": "reserved", "budget_seconds": caps,
            "charged_seconds": caps, "reserved_monotonic_s": start, "reserved_unix": time.time(),
            "inputs": file_id(RUN / "inputs.json"), "runner": file_id(RUN / "runner.json"),
            "assignment": selected, "scheduler_mask": mask, "scheduler_device_order": order,
            "shutdown_margin_seconds": SHUTDOWN, "arms": {arm: {"uuid": uuid} for arm, uuid in selected.items()},
        }
        ledger["attempts"][mode] = entry
        ledger["charged_gpu_seconds"] = total_charged(ledger)
        ledger["remaining_gpu_seconds"] = CAP - ledger["charged_gpu_seconds"]
        write_json(ledger_path, ledger, replace=True)
        result = run_pair(mode, entry, ledger, ledger_path, inputs, snapshot)
        print(f"{mode} {result['state']}: {selected}; charged {result['charged_seconds']}; "
              f"remaining {ledger['remaining_gpu_seconds']} GPU seconds; failures {result['failures']}", flush=True)
        return 0 if result["state"] == "passed" else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "formal"])
    args = ap.parse_args()
    return supervise(args.mode)


if __name__ == "__main__":
    raise SystemExit(main())
