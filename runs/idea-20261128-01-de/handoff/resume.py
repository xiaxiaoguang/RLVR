"""Forecast and launch the resumed formal D/E run on a new machine (two GPUs, one arm each).

    python resume.py forecast [--d-step 350 --e-step 300]
    python resume.py launch --data-root DATA_ROOT --env ENV_DIR --cap-seconds 79081 [--d-step 350 --e-step 300]
                            [--name resume] [--allow-any-gpu]

forecast: GPU seconds needed to finish both arms to step 500 from the given steps, from the original
  run's own records (committed): mean seconds/step of the last 50 trained steps (metrics.jsonl), the
  last three durations of full (E1-E4 + probe) and probe-only evals (formal-{arm}.log), plus startup,
  checkpoint saves and the 30 s shutdown margin. The schedule (E1-E4 every 50, probe every 25, final
  step) comes from inputs.json and is unchanged.
launch: refuses (exit 3, nothing started) if the forecast exceeds --cap-seconds; otherwise picks two
  idle GPUs inside CUDA_VISIBLE_DEVICES (never widened; GTX 1080 Ti required unless --allow-any-gpu),
  writes a NEW ledger <run>/<name>-accounting.json for this machine, and starts each arm under
  cutoff.py (hard per-arm deadline = budget - 30 s, own process group). On SIGTERM/SIGINT/SIGHUP or any
  failure both groups are drained and the ledger is settled (ceil(elapsed) per arm when cleanup is
  verified, else the full budget). --source NAME continues from <run>/NAME/{D,E}/.../ckpt/step-N of an
  earlier resumed attempt with trainer_state.pt. Outputs: <run>/<name>/{D,E}/ (small) and
  DATA_ROOT/runs/idea-20261128-01-de/<name>/{D,E}/ (checkpoints with trainer_state.pt, rollouts).
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

HERE = Path(os.path.abspath(__file__)).parent
RUN = HERE.parent
ROOT = RUN.parents[1]
sys.path.insert(0, str(RUN))
from control import cuda_mask_cards, exclusive, gpu_snapshot

ARMS = {"D": "rl-pt-tree-mix-cf0.0035-s0-matched_p_shallow-G8-s0-de-d",
        "E": "rl-pt-tree-mix-cf0.0035-s0-matched_p_deep-G8-s0-de-e"}
STEPS, SHUTDOWN, STARTUP, SAVE = 500, 30, 180, 30
SAVE_STEPS = range(50, 501, 50)


def jl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def forecast_arm(arm: str, start: int) -> dict:
    metrics = jl(RUN / "formal" / arm / ARMS[arm] / "metrics.jsonl")
    last = metrics[-50:]
    per_step = sum(r["sec_rollout"] + r["sec_update"] for r in last) / len(last)
    windows = [metrics[i:i + 25] for i in range(0, len(metrics) - 24, 25)]
    slow = max(sum(r["sec_rollout"] + r["sec_update"] for r in w) / len(w) for w in windows)
    log = (RUN / f"formal-{arm}.log").read_text(errors="replace").replace("\r", "\n")
    full, probe = [], []
    for line in log.splitlines():
        m = re.match(r"^\[eval step (\d+)\] (.*) \((\d+)s", line)
        if m and int(m.group(1)) > 0:
            (full if " E1 " in f" {m.group(2)} " else probe).append(int(m.group(3)))
    sched = json.loads((RUN / "inputs.json").read_text())["schedules"]["formal"]
    full_steps = [s for s in sched["E1"] if s > start]
    probe_steps = [s for s in sched["probe"] if s > start and s not in sched["E1"]]
    n_train, n_save = STEPS - start, len([s for s in SAVE_STEPS if s > start])
    full_s, probe_s = sum(full[-3:]) / 3, sum(probe[-3:]) / 3
    total = n_train * per_step + len(full_steps) * full_s + len(probe_steps) * probe_s + STARTUP + n_save * SAVE + SHUTDOWN
    slow_total = n_train * slow + len(full_steps) * max(full) + len(probe_steps) * max(probe) + STARTUP + n_save * SAVE + SHUTDOWN
    return {"resume_step": start, "train_steps": n_train, "train_seconds_per_step_last50": per_step,
            "train_seconds_per_step_slowest_25_window": slow, "full_eval_steps": full_steps,
            "probe_only_eval_steps": probe_steps, "full_eval_seconds_last3_mean": full_s,
            "probe_eval_seconds_last3_mean": probe_s, "checkpoint_saves": n_save, "startup_seconds": STARTUP,
            "save_seconds_each": SAVE, "shutdown_seconds": SHUTDOWN, "projected_seconds": math.ceil(total),
            "slow_case_seconds": math.ceil(slow_total)}


def forecast(steps: dict) -> dict:
    arms = {arm: forecast_arm(arm, s) for arm, s in steps.items()}
    acc = json.loads((RUN / "accounting.json").read_text())
    return {"arms": arms, "total_projected_seconds": sum(a["projected_seconds"] for a in arms.values()),
            "total_slow_case_seconds": sum(a["slow_case_seconds"] for a in arms.values()),
            "original_cap_remaining_seconds": acc["remaining_gpu_seconds"],
            "basis": "GTX 1080 Ti, fp32, original logs; another GPU type changes these numbers"}


def pick_gpus(allow_any: bool) -> dict:
    snapshot = gpu_snapshot()
    cards = snapshot["cards"]
    busy = {app["uuid"] for app in snapshot["apps"]}
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    permitted = cuda_mask_cards(cards, mask, os.environ.get("CUDA_DEVICE_ORDER"))
    allowed = sorted((c for c in cards if c["uuid"] in permitted), key=lambda c: c["index"])
    ok = [c for c in allowed if (allow_any or "1080 Ti" in c["name"]) and c["uuid"] not in busy
          and c["used_mib"] <= 16 and c["utilization_pct"] == 0]
    if len(ok) < 2:
        raise SystemExit(f"need two idle {'GPUs' if allow_any else 'GTX 1080 Ti'} inside CUDA_VISIBLE_DEVICES={mask!r}; "
                         f"found {[(c['index'], c['name'], c['used_mib'], c['utilization_pct']) for c in allowed]}")
    return {"D": ok[0], "E": ok[1]}


def members(pgid):
    out = []
    for e in Path("/proc").iterdir():
        if e.name.isdecimal():
            try:
                if os.getpgid(int(e.name)) == pgid and e.joinpath("stat").read_text().rsplit(") ", 1)[1][0] != "Z":
                    out.append(int(e.name))
            except (ProcessLookupError, FileNotFoundError, PermissionError):
                pass
    return out


def drain(procs: dict) -> dict:
    live = dict(procs)
    for sig, grace in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        for arm, p in list(live.items()):
            p.poll()
            if not members(p.pid):
                del live[arm]
                continue
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                pass
        until = time.monotonic() + grace
        while live and time.monotonic() < until:
            for arm, p in list(live.items()):
                if p.poll() is not None and not members(p.pid):
                    del live[arm]
            time.sleep(0.1)
    return {arm: p.poll() is not None and not members(p.pid) for arm, p in procs.items()}


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".writing")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def launch(args, steps):
    fc = forecast(steps)
    print(json.dumps(fc, indent=1), flush=True)
    need_s = fc["total_projected_seconds"]
    if need_s > args.cap_seconds:
        print(f"NOT LAUNCHED: forecast {need_s} GPU-s > cap {args.cap_seconds}. The PI decides the budget on this "
              f"machine (slow-window estimate {fc['total_slow_case_seconds']} GPU-s).", flush=True)
        return 3
    with exclusive(RUN / "resume.lock"):
        return run_pair(args, steps, fc)


def run_pair(args, steps, fc):
    name, data_root, env_dir = args.name, Path(os.path.abspath(args.data_root)), Path(os.path.abspath(args.env))
    ledger_path, status_path = RUN / f"{name}-accounting.json", RUN / f"{name}-status.json"
    outs = {arm: RUN / name / arm for arm in ARMS}
    bulks = {arm: data_root / "runs" / RUN.name / name / arm for arm in ARMS}
    for p in [ledger_path, status_path, *outs.values(), *bulks.values()]:
        if p.exists() or p.is_symlink():
            raise SystemExit(f"refusing to overwrite {p}; use a new --name for another attempt")
    for arm, s in steps.items():
        ck = RUN / args.source / arm / ARMS[arm] / "ckpt" / f"step-{s}"
        if not (ck / "model.safetensors").is_file():
            raise SystemExit(f"missing resume checkpoint {ck} (run bootstrap.sh --only place)")
        if args.source != "formal" and not (ck / "trainer_state.pt").is_file():
            raise SystemExit(f"{ck} has no trainer_state.pt; select a complete checkpoint")
    gpus = pick_gpus(args.allow_any_gpu)
    spare = args.cap_seconds - fc["total_projected_seconds"]
    budget = {"D": fc["arms"]["D"]["projected_seconds"] + spare // 2,
              "E": fc["arms"]["E"]["projected_seconds"] + spare - spare // 2}
    ledger = {"machine": socket.gethostname(), "name": name, "cap_seconds": args.cap_seconds,
              "note": "new ledger for this machine; the original machine's ledger is runs/idea-20261128-01-de/accounting.json",
              "forecast": fc, "budget_seconds": budget, "charged_seconds": dict(budget), "state": "reserved",
              "reserved_unix": time.time(), "source": args.source,
              "arms": {a: {"gpu": gpus[a], "resume_step": steps[a]} for a in ARMS}}
    write_json(ledger_path, ledger)
    stopping = []
    prev = {s: signal.signal(s, lambda sig, frame: stopping.append(signal.Signals(sig).name))
            for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    procs, t0, failures = {}, time.monotonic(), []
    try:
        for arm in ARMS:
            ck = RUN / args.source / arm / ARMS[arm] / "ckpt" / f"step-{steps[arm]}"
            cmd = ["uv", "run", "--project", str(env_dir), "--frozen", "--offline", "--no-sync", "python",
                   str(HERE / "resume_worker.py"), arm, gpus[arm]["uuid"],
                   "--config", str(HERE / "rendered" / f"resume-{arm}.yaml"), "--resume-from", str(ck),
                   "--resume-step", str(steps[arm]), "--resume-rollouts", str(ck.parent.parent / "rollouts.jsonl"),
                   "--out", str(outs[arm]), "--bulk", str(bulks[arm])] + (["--allow-any-gpu"] if args.allow_any_gpu else [])
            seconds = budget[arm] - SHUTDOWN - (time.monotonic() - t0)
            wrapped = [sys.executable, str(RUN / "cutoff.py"), "--signal=TERM", "--kill-after=5s", f"{seconds:.3f}s", *cmd]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[arm]["uuid"], PYTHONPATH=str(ROOT))
            log = RUN / f"{name}-{arm}.log"
            with open(log, "x") as f:
                procs[arm] = subprocess.Popen(wrapped, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT,
                                              start_new_session=True)
            ledger["arms"][arm].update(pgid=procs[arm].pid, spawn_offset_s=time.monotonic() - t0, argv=wrapped)
        write_json(ledger_path, ledger)
        done = {}
        while len(done) < len(ARMS) and not stopping:
            for arm, p in procs.items():
                if arm not in done and p.poll() is not None:
                    done[arm] = time.monotonic() - t0
                    ledger["arms"][arm].update(returncode=p.returncode, exit_offset_s=done[arm])
                    if p.returncode != 0:
                        failures.append(f"{arm}: exit {p.returncode}, see {name}-{arm}.log")
            if failures:
                break
            time.sleep(1)
        if stopping:
            failures.append(f"interrupted by {stopping[0]}")
    except BaseException as exc:  # noqa: BLE001 - always settle the ledger
        failures.append(f"{type(exc).__name__}: {exc}")
    finally:
        clean = drain(procs)
        elapsed = time.monotonic() - t0
        for arm in ARMS:
            a = ledger["arms"][arm]
            a.setdefault("exit_offset_s", elapsed if arm in procs else 0.0)
            a["cleanup_verified"] = clean.get(arm, True)
            used = a["exit_offset_s"] - a.get("spawn_offset_s", 0.0)
            ledger["charged_seconds"][arm] = min(budget[arm], math.ceil(used)) if a["cleanup_verified"] else budget[arm]
        ledger["charged_total_seconds"] = sum(ledger["charged_seconds"].values())
        ledger["remaining_seconds"] = args.cap_seconds - ledger["charged_total_seconds"]
        ledger["failures"] = failures
        ledger["state"] = "failed" if failures else "settled"
        ledger["settled_unix"] = time.time()
        write_json(ledger_path, ledger)
        for s, h in prev.items():
            signal.signal(s, h)
    trained = {}
    for arm in ARMS:
        t = outs[arm] / "training.json"
        trained[arm] = json.loads(t.read_text()) if t.exists() else None
        if not failures and (trained[arm] or {}).get("status") != "passed":
            failures.append(f"{arm}: no passed training.json")
    status = {"state": "passed" if not failures else "failed", "failures": failures, "training": trained,
              "ledger": str(ledger_path)}
    write_json(status_path, status)
    print(f"{name} {status['state']}: charged {ledger['charged_seconds']}, remaining {ledger['remaining_seconds']} "
          f"of {args.cap_seconds}; failures {failures}", flush=True)
    return 0 if not failures else 1


def run_name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise argparse.ArgumentTypeError("run name must be a single path component of letters, digits, dots, _ or -")
    return value


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["forecast", "launch"])
    ap.add_argument("--d-step", type=int, default=350)
    ap.add_argument("--e-step", type=int, default=300)
    ap.add_argument("--cap-seconds", type=int, default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--env", default=None)
    ap.add_argument("--name", type=run_name, default="resume")
    ap.add_argument("--source", type=run_name, default="formal",
                    help="run whose checkpoints/rollouts to continue: formal (original) or an earlier --name "
                         "(requires trainer_state.pt)")
    ap.add_argument("--allow-any-gpu", action="store_true")
    args = ap.parse_args()
    steps = {"D": args.d_step, "E": args.e_step}
    for arm, s in steps.items():
        if s not in SAVE_STEPS or s >= STEPS:
            raise SystemExit(f"{arm} resume step must be a saved checkpoint step in 50..450, got {s}")
    if args.cmd == "forecast":
        print(json.dumps(forecast(steps), indent=1))
        return 0
    if args.cap_seconds is None or not args.data_root or not args.env:
        raise SystemExit("launch needs --cap-seconds, --data-root and --env")
    return launch(args, steps)


if __name__ == "__main__":
    raise SystemExit(main())
