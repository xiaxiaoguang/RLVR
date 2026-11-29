"""Budget, reservation and process-group guards shared by smoke and formal jobs."""
from contextlib import contextmanager
import csv
import fcntl
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from common import ARMS, CAP, RUN, SHUTDOWN, SMOKE_CAP, need, sync_dir


@contextmanager
def exclusive(path):
    # flock read-only for an existing cross-run lock.
    with path.open("r" if path.exists() else "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def claim(path, token):
    with path.open("x") as f:
        f.write(f"{token}\n")
        f.flush()
        os.fsync(f.fileno())
    sync_dir(path.parent)


def new_ledger():
    return {"cap_seconds": CAP, "smoke_cap_seconds_per_arm": SMOKE_CAP, "attempts": {}}


def total_charged(ledger):
    need(ledger["cap_seconds"] == CAP and ledger["smoke_cap_seconds_per_arm"] == SMOKE_CAP, "ledger cap mismatch")
    total = 0
    for mode, entry in ledger["attempts"].items():
        budget = entry["budget_seconds"]
        charge = entry["charged_seconds"]
        need(mode in ("smoke", "formal") and budget.keys() == charge.keys() == ARMS.keys(), "invalid attempt")
        for arm, seconds in charge.items():
            need(type(seconds) is int and type(budget[arm]) is int and
                 0 <= seconds <= budget[arm] <= CAP, "invalid arm accounting")
            if mode == "smoke":
                need(budget[arm] <= SMOKE_CAP, "smoke allocation too large")
            if entry["state"] in ("reserved", "cleanup_uncertain"):
                need(seconds == budget[arm] or entry["arms"][arm]["cleanup_verified"], "uncertain card unreserved")
            total += seconds
    need(total <= CAP, "shared GPU cap overrun")
    return total


def allocation(ledger, mode, forecast=None):
    remaining = CAP - total_charged(ledger)
    attempts = ledger["attempts"]
    need(mode not in attempts, f"{mode} already reserved or finished")
    need(not any(e["state"] in ("reserved", "cleanup_uncertain") for e in attempts.values()),
         "earlier GPU reservation needs confirmed cleanup")
    if mode == "smoke":
        need(remaining >= len(ARMS) * SMOKE_CAP, "not enough shared allocation for requested smoke")
        return dict.fromkeys(ARMS, SMOKE_CAP)
    need(attempts.get("smoke", {}).get("state") == "passed", "formal launch requires both successful smokes")
    floors = {arm: math.ceil(forecast[arm]) for arm in ARMS}
    need(all(v > SHUTDOWN for v in floors.values()), "invalid formal time forecast")
    spare = remaining - sum(floors.values())
    need(spare >= 0, f"forecast exceeds available GPU seconds: need {sum(floors.values())}, have {remaining}")
    # Both have the same settings but E can have a different training cost.
    return {"D": floors["D"] + spare // 2, "E": floors["E"] + spare - spare // 2}


def charge_arm(budget, elapsed, cleanup_verified):
    if not cleanup_verified:
        return budget
    return min(budget, math.ceil(elapsed))


def overlap(intervals):
    return max(0.0, min(end for _, end in intervals) - max(start for start, _ in intervals))


def cuda_mask_cards(cards, mask, device_order):
    """Resolve permission conservatively, including CUDA's stop-at-invalid rule."""
    if mask is None:
        return {card["uuid"] for card in cards}
    numeric = sorted(cards, key=lambda c: c["pci"]) if device_order == "PCI_BUS_ID" else None
    tokens = mask.split(",")
    # For unknown CUDA device ordering, a complete pure numeric permutation
    # authorizes every physical device under any ordering.
    if numeric is None and all(t.isdecimal() for t in tokens):
        if len(tokens) == len(cards) and {str(i) for i in range(len(cards))} == set(tokens):
            return {card["uuid"] for card in cards}
        return set()
    selected = set()
    for token in tokens:
        matches = [c["uuid"] for c in cards if token.startswith("GPU-") and c["uuid"].startswith(token)]
        if numeric is not None and token.isdecimal() and int(token) < len(numeric):
            matches = [numeric[int(token)]["uuid"]]
        if len(matches) != 1 or matches[0] in selected:
            break
        selected.add(matches[0])
    return selected


def select_cards(snapshot, mask, device_order):
    cards = snapshot["cards"]
    permitted = cuda_mask_cards(cards, mask, device_order)
    allowed = sorted((c for c in cards if c["uuid"] in permitted and c["name"] == "NVIDIA GeForce GTX 1080 Ti"),
                     key=lambda c: c["index"])
    need(len(allowed) == len(ARMS), f"need two allocated GTX 1080 Ti, mask={mask!r}, permitted={sorted(permitted)}")
    return {arm: card["uuid"] for arm, card in zip(ARMS, allowed)}


def _nvidia(fields, query):
    raw = subprocess.check_output(
        ["nvidia-smi", f"--query-{query}={fields}", "--format=csv,noheader,nounits"], text=True, timeout=2,
    )
    return list(csv.reader(raw.splitlines(), skipinitialspace=True))


def gpu_snapshot():
    cards = [
        {"index": int(index), "uuid": uuid, "pci": pci.lower(), "name": name,
         "total_mib": int(total), "used_mib": int(used), "utilization_pct": int(util)}
        for index, uuid, pci, name, total, used, util in _nvidia(
            "index,uuid,pci.bus_id,name,memory.total,memory.used,utilization.gpu", "gpu")
    ]
    apps = [{"uuid": uuid, "pid": int(pid)} for uuid, pid in _nvidia("gpu_uuid,pid", "compute-apps")]
    return {"cards": cards, "apps": apps}


def require_idle(snapshot, selection):
    by_uuid = {c["uuid"]: c for c in snapshot["cards"]}
    for arm, uuid in selection.items():
        card = by_uuid[uuid]
        pids = [a["pid"] for a in snapshot["apps"] if a["uuid"] == uuid]
        need(not pids and card["used_mib"] <= 16 and card["utilization_pct"] == 0,
             f"{arm} GPU not idle: {card}, compute PIDs={pids}")


def pgid_of(pid):
    try:
        return os.getpgid(pid)
    except ProcessLookupError:
        return None


def group_members(pgid):
    members = []
    for entry in Path("/proc").iterdir():
        if entry.name.isdecimal() and pgid_of(int(entry.name)) == pgid:
            try:
                state = entry.joinpath("stat").read_text().rsplit(") ", 1)[1][0]
            except (FileNotFoundError, ProcessLookupError):
                continue
            if state != "Z":
                members.append(int(entry.name))
    return members


def launch(command, here, env, log, deadline):
    seconds = math.floor((deadline - time.monotonic()) * 1000) / 1000
    need(seconds > 0, "execution cutoff before spawn")
    # Local guardian: host /usr/bin/timeout is uutils 0.10.0 and does not
    # settle this process group inside the cleanup window.
    cmd = [sys.executable, str(RUN / "cutoff.py"), "--signal=TERM", "--kill-after=5s", f"{seconds:.3f}s", *command]
    with log.open("x") as f:
        proc = subprocess.Popen(cmd, cwd=here, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    return proc, cmd


def drain(processes):
    """Terminate only the new sessions we own, with a bounded grace for both together."""
    live = dict(processes)
    for sig, grace in ((signal.SIGTERM, 3), (signal.SIGKILL, 2)):
        for arm, proc in list(live.items()):
            proc.poll()
            if not group_members(proc.pid):
                del live[arm]
                continue
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass
        until = time.monotonic() + grace
        while live and time.monotonic() < until:
            for arm, proc in list(live.items()):
                if proc.poll() is not None and not group_members(proc.pid):
                    del live[arm]
            if live:
                time.sleep(0.05)
    return {arm: proc.poll() is not None and not group_members(proc.pid) for arm, proc in processes.items()}


def policy_checks():
    ledger = new_ledger()
    alloc = allocation(ledger, "smoke")
    need(alloc == {"D": 900, "E": 900}, "smoke allocation")
    entry = {"state": "reserved", "budget_seconds": alloc, "charged_seconds": alloc}
    ledger["attempts"]["smoke"] = entry
    need(total_charged(ledger) == 1800, "active reservations must add")
    for mode in ("smoke", "formal"):
        try:
            allocation(ledger, mode, dict.fromkeys(ARMS, 100_000))
        except RuntimeError:
            pass
        else:
            raise AssertionError("restart launched through outstanding reservation")
    simultaneous = {"D": (10, 190.5), "E": (15, 225.0)}
    charges = {arm: charge_arm(alloc[arm], end - start, True) for arm, (start, end) in simultaneous.items()}
    need(charges == {"D": 181, "E": 210}, "overlapping interval charges")
    need(overlap(list(simultaneous.values())) == 175.5, "overlap time")
    need(charge_arm(900, 12.5, False) == 900 and charge_arm(900, 900.1, True) == 900, "cleanup/cap guard")
    entry.update(state="passed", charged_seconds=charges)
    budget = allocation(ledger, "formal", {"D": 131_000, "E": 136_000})
    need(sum(budget.values()) + sum(charges.values()) == CAP and budget["E"] > budget["D"], "shared cutoff split")
    try:
        allocation(ledger, "formal", {"D": 135_000, "E": 135_000})
    except RuntimeError:
        pass
    else:
        raise AssertionError("formal forecast over cap accepted")
    cards = [{"uuid": f"GPU-{u}", "index": i, "pci": str(i), "name": "NVIDIA GeForce GTX 1080 Ti"}
             for i, u in enumerate(("abc", "def"))]
    for mask in (None, "0,1", "1,0", "GPU-d,GPU-abc"):
        need(select_cards({"cards": cards}, mask, None) == {"D": "GPU-abc", "E": "GPU-def"}, "valid pair mask")
    for mask in ("", "-1", "0", "GPU-abc", "GPU-abc,-1,GPU-def", "GPU-abc,GPU-abc,GPU-def"):
        try:
            select_cards({"cards": cards}, mask, None)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"mask widened: {mask}")
    return {"add_overlapping_charges": charges, "process_overlap_seconds": 175.5, "formal_budgets": budget,
            "reserved_restart_rejected": True, "uncertain_cleanup_charges_full": True,
            "forecast_over_cap_rejected": True, "tested_mask_preservation": True}
