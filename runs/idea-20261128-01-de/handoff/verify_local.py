"""GPU-free acceptance checks on a placed checkout (bootstrap.sh stage `verify`). Run with the RLVR-rl1080 env:

    CUDA_VISIBLE_DEVICES= python runs/idea-20261128-01-de/handoff/verify_local.py --scratch DATA_ROOT/handoff-tests [--skip-cpu-test]

Checks (all must pass; receipt handoff/verify/verify.json):
  manifest   every MANIFEST row resolves under RLVR_ROOT with its size and sha256
  inputs     files of the original inputs.json that were transferred have the original sha256
             (base, datasets, eval tables, tiny probe, order, configs, dataset specs, task config, rlvr/*.py,
             env lock); scripts/grpo.py is the only code file allowed to differ (resume entry)
  order      the static sampler (seed 0, B=64, 500 steps) rebuilt from each frozen dataset reproduces
             order/expected-{D,E}.jsonl, through resume_worker's observed sampler; the original sampled-pids
             logs are prefixes of it
  schedule   the eval schedule of the rendered configs equals inputs.json schedules.formal
  configs    rendered resume configs differ from formal-{D,E}.yaml only in the four path keys
  ckpts      resume checkpoints and base: same tensor names/shapes, all float32
  preflight  scripts/grpo.py --preflight --device cpu --resume-from <ckpt> passes for both arms
  stop       stop_state.py on the placed run equals the committed stop-state.json
  cpu_test   cpu_resume_test.py (exact resume identical, warm restart keeps schedule) passes
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(os.path.abspath(__file__)).parent
RUN = HERE.parent
ROOT = RUN.parents[1]
RUN_REL = "runs/idea-20261128-01-de"
ARMS = {"D": "rl-pt-tree-mix-cf0.0035-s0-matched_p_shallow-G8-s0-de-d",
        "E": "rl-pt-tree-mix-cf0.0035-s0-matched_p_deep-G8-s0-de-e"}
RESUME = {"D": 350, "E": 300}
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def jl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def check_manifest():
    with open(HERE / "MANIFEST.tsv", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    bad = [r["dest_relpath"] for r in rows if not (ROOT / r["dest_relpath"]).is_file()
           or (ROOT / r["dest_relpath"]).stat().st_size != int(r["size_bytes"])
           or sha256(ROOT / r["dest_relpath"]) != r["sha256"]]
    return not bad, {"rows": len(rows), "bytes": sum(int(r["size_bytes"]) for r in rows), "bad": bad}


def map_input(old_root, path, env_dir):
    if path.startswith(old_root + f"/{RUN_REL}/worktree/"):
        return ROOT / path[len(old_root + f"/{RUN_REL}/worktree/"):]
    if path.startswith(old_root + "/"):
        return ROOT / path[len(old_root) + 1:]
    name = Path(path).name
    if "/envs/RLVR-rl1080/" in path:
        return HERE / "env" / name
    return None


def check_inputs(old_root, env_dir):
    inputs = json.loads((RUN / "inputs.json").read_text())
    equal, differ, absent = [], [], []
    for path, ident in inputs["files"].items():
        new = map_input(old_root, path, env_dir)
        if new is None or not new.is_file():
            absent.append(path)
        elif sha256(new) == ident["sha256"]:
            equal.append(str(new.relative_to(ROOT)) if str(new).startswith(str(ROOT)) else str(new))
        else:
            differ.append(str(new))
    env_lock = Path(env_dir) / "uv.lock" if env_dir else None
    env_ok = env_lock is None or sha256(env_lock) == sha256(HERE / "env" / "uv.lock")
    allowed_diff = [str(ROOT / "scripts/grpo.py")]
    required = [f"{RUN_REL}/datasets/matched_p_shallow.jsonl", f"{RUN_REL}/datasets/matched_p_deep.jsonl",
                f"{RUN_REL}/order/expected-D.jsonl", f"{RUN_REL}/order/expected-E.jsonl",
                "checkpoints/tree-v1/pt-tree-mix-cf0.0035-s0/model.safetensors"] + \
               [f"runs/idea-20261121-01-comparison-prep/data-root/eval/v1/{n}.jsonl" for n in ("E1", "E2", "E3", "E4", "probe", "calib")]
    ok = differ == allowed_diff and all(r in equal for r in required) and env_ok
    return ok, {"equal": len(equal), "differ": differ, "allowed_to_differ": allowed_diff,
                "not_transferred": absent, "env_lock_matches_committed": env_ok}


def check_order():
    from rlvr.sampler import ProblemSampler
    from resume_worker import observed_sampler
    out, ok = {}, True
    for arm, name in ARMS.items():
        cfg = __import__("yaml").safe_load((HERE / "rendered" / f"resume-{arm}.yaml").read_text())
        rows = jl(cfg["data"]["dataset"])
        expected = jl(RUN / "order" / f"expected-{arm}.jsonl")
        cls, count = observed_sampler(ProblemSampler, expected, [r["pid"] for r in rows], RESUME[arm], None)
        s = cls([r["depth"] for r in rows], "static", "shuffle", cfg["seed"], 500 * 64)
        for _ in range(500):
            s.sample(64)
        orig = jl(RUN / "formal" / arm / "sampled-pids.jsonl")
        good = count["n"] == 500 and orig == expected[:len(orig)]
        ok &= good
        out[arm] = {"steps_reproduced": count["n"], "original_sampled_steps": len(orig), "ok": good}
    return ok, out


def check_schedule():
    import yaml
    sched = json.loads((RUN / "inputs.json").read_text())["schedules"]["formal"]
    out, ok = {}, True
    for arm in ARMS:
        rc = yaml.safe_load((HERE / "rendered" / f"resume-{arm}.yaml").read_text())["rl"]
        steps = rc["steps"]
        due = lambda s, every: s in (0, steps) or (every > 0 and s % every == 0)  # as in scripts/grpo.py
        got = {n: [s for s in range(steps + 1) if due(s, rc["eval_every"])] for n in rc["eval_sets"]}
        got[rc["probe_set"]] = [s for s in range(steps + 1) if due(s, rc["probe_every"])]
        out[arm] = got == sched
        ok &= out[arm]
    return ok, out


def check_configs():
    receipt = json.loads((HERE / "rendered" / "place.json").read_text())["rendered"]
    text = "".join((HERE / "rendered" / f"resume-{a}.yaml").read_text() for a in ARMS)
    old = {v["old_root"] for v in receipt.values()}
    ok = all(o not in text for o in old) and set(receipt) == set(ARMS)
    return ok, {a: v["changed"] for a, v in receipt.items()}


def check_ckpts():
    from safetensors import safe_open

    def header(p):
        with safe_open(str(p), framework="pt") as f:
            return {k: (tuple(f.get_slice(k).get_shape()), f.get_slice(k).get_dtype()) for k in f.keys()}
    base = header(ROOT / "checkpoints/tree-v1/pt-tree-mix-cf0.0035-s0/model.safetensors")
    out, ok = {"base_tensors": len(base)}, all(d == "F32" for _, d in base.values())
    for arm, name in ARMS.items():
        h = header(RUN / "formal" / arm / name / "ckpt" / f"step-{RESUME[arm]}" / "model.safetensors")
        good = h == base
        out[arm] = {"step": RESUME[arm], "same_names_shapes_dtypes_as_base": good}
        ok &= good
    return ok, out


def check_preflight(scratch):
    out, ok = {}, True
    for arm, name in ARMS.items():
        ck = RUN / "formal" / arm / name / "ckpt" / f"step-{RESUME[arm]}"
        cmd = [sys.executable, str(ROOT / "scripts/grpo.py"), "--config", str(HERE / "rendered" / f"resume-{arm}.yaml"),
               "--device", "cpu", "--preflight", "--resume-from", str(ck),
               f"paths.runs={scratch / ('preflight-' + arm)}"]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        good = p.returncode == 0 and '"status": "preflight_passed"' in p.stdout
        out[arm] = {"returncode": p.returncode, "ok": good, "tail": (p.stdout + p.stderr)[-400:] if not good else ""}
        ok &= good
    return ok, out


def check_stop(scratch):
    path = scratch / "stop-state.json"
    subprocess.run([sys.executable, str(HERE / "stop_state.py"), "--run", str(RUN), "--out", str(path)],
                   check=True, capture_output=True)
    same = json.loads(path.read_text()) == json.loads((HERE / "stop-state.json").read_text())
    return same, {"recomputed": str(path), "equal_to_committed": same}


def check_cpu(scratch):
    out = scratch / f"cpu-resume-{time.strftime('%Y%m%dT%H%M%S')}"
    receipt = HERE / "verify" / "cpu-resume-test.json"
    p = subprocess.run([sys.executable, str(HERE / "cpu_resume_test.py"), "--config",
                        str(HERE / "rendered" / "resume-D.yaml"), "--out", str(out), "--receipt", str(receipt)],
                       cwd=ROOT, capture_output=True, text=True)
    return p.returncode == 0, {"returncode": p.returncode, "out": str(out), "receipt": str(receipt),
                               "tail": p.stdout[-600:] + p.stderr[-600:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True, help="directory for test outputs (bulky: put it on the data disk)")
    ap.add_argument("--env", default=None, help="uv project dir of the env in use (lock compared with the committed one)")
    ap.add_argument("--skip-cpu-test", action="store_true")
    args = ap.parse_args()
    scratch = Path(os.path.abspath(args.scratch))
    scratch.mkdir(parents=True, exist_ok=True)
    (HERE / "verify").mkdir(exist_ok=True)
    place = json.loads((HERE / "rendered" / "place.json").read_text())
    old_root = place["rendered"]["D"]["old_root"]
    t0 = time.monotonic()
    checks = {
        "manifest": lambda: check_manifest(), "inputs": lambda: check_inputs(old_root, args.env),
        "order": check_order, "schedule": check_schedule, "configs": check_configs, "ckpts": check_ckpts,
        "preflight": lambda: check_preflight(scratch), "stop": lambda: check_stop(scratch),
    }
    if not args.skip_cpu_test:
        checks["cpu_test"] = lambda: check_cpu(scratch)
    res = {}
    for name, fn in checks.items():
        t = time.monotonic()
        try:
            ok, detail = fn()
        except Exception as exc:  # noqa: BLE001 - report every check
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        res[name] = {"ok": bool(ok), "seconds": round(time.monotonic() - t, 1), "detail": detail}
        print(f"[verify] {name}: {'ok' if ok else 'FAILED'} ({res[name]['seconds']}s)", flush=True)
    status = "passed" if all(v["ok"] for v in res.values()) else "failed"
    receipt = {"status": status, "rlvr_root": str(ROOT), "seconds": round(time.monotonic() - t0, 1),
               "cpu_test_skipped": args.skip_cpu_test, "checks": res}
    (HERE / "verify" / "verify.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"[verify] {status}; receipt {HERE / 'verify' / 'verify.json'}")
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
