"""CPU-only check of the scripts/grpo.py resume path on the real base model and D dataset, tiny config.

    CUDA_VISIBLE_DEVICES= python runs/idea-20261128-01-de/handoff/cpu_resume_test.py \
        --config <formal-D.yaml or rendered resume-D.yaml> --out <new dir> [--receipt cpu-resume-test.json]

A: uninterrupted 4 steps (B=2 prompts x G=4, probe of the 2-problem tiny-data at steps 0/2/4, checkpoints
   at steps 2 and 4, --save-trainer-state).
B: exact resume from A's step-2 checkpoint including trainer_state.pt, steps 3..4.
C: warm restart from a copy of A's step-2 checkpoint WITHOUT trainer_state.pt (the situation of the
   formal D/E checkpoints), with --resume-rollouts A/rollouts.jsonl, steps 3..4.
The receipt records, per step 3..4, which values match A. Expected: B matches A in everything except
timings; C matches A in step indices, prompts, LR, eval steps and sampler stats, and differs in values
that depend on AdamW moments and the sampling RNG. Nothing outside --out is written (except --receipt).
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import yaml

HERE = Path(os.path.abspath(__file__)).parent
ROOT = HERE.parents[2]  # RLVR_ROOT (branch checkout)
TIMING = {"sec_rollout", "sec_update", "gpu_mem_gb", "sec"}
# Sampler counters that must continue exactly after a warm restart. mean_p_online is not in this list:
# it includes the new step's own rewards, which change once the RNG/optimizer differ; the replay itself is
# checked against the logged p_online (resumed_from.json "replay.max_abs_p_online_diff").
SAMPLER_COUNTERS = ("n_seen", "n_eligible", "n_fill", "n_unique", "step", "rollouts", "lr")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def jl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def tiny_config(src: Path, runs: Path) -> dict:
    cfg = yaml.safe_load(src.read_text())
    run = Path(cfg["data"]["dataset"]).parent.parent  # <run>/datasets/x.jsonl -> <run>
    cfg = copy.deepcopy(cfg)
    cfg["rl"].update(steps=4, prompts_per_step=2, group_size=4, gen_batch_size=8, eval_sets=[], probe_set="probe",
                     eval_every=0, probe_every=2, kl_every=2, save_at=[0.5], save_final=True, tag="cpu-resume-test")
    cfg["paths"].update(data=str(run / "tiny-data"), runs=str(runs))
    return cfg


def run(args, log, env):
    t = time.monotonic()
    with open(log, "w") as f:
        code = subprocess.call([sys.executable, str(ROOT / "scripts/grpo.py"), *args], cwd=ROOT, env=env,
                               stdout=f, stderr=subprocess.STDOUT)
    if code != 0:
        sys.exit(f"grpo.py failed ({code}), see {log}")
    return time.monotonic() - t


def one_dir(runs: Path) -> Path:
    (d,) = [p for p in runs.iterdir() if p.is_dir()]
    return d


def compare(a_rows, x_rows, key="step"):
    """Per step: fields equal / different between two lists of metric rows."""
    a = {r[key]: r for r in a_rows}
    out = {}
    for r in x_rows:
        ref = a[r[key]]
        fields = sorted((set(r) | set(ref)) - TIMING)
        out[r[key]] = {"same": [k for k in fields if r.get(k) == ref.get(k)],
                       "different": [k for k in fields if r.get(k) != ref.get(k)]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--receipt", default=None)
    ap.add_argument("--threads", default="4")
    args = ap.parse_args()
    out = Path(os.path.abspath(args.out))
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=args.threads, MKL_NUM_THREADS=args.threads,
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    t0 = time.monotonic()
    common = ["--device", "cpu", "--save-trainer-state"]
    cfgs = {}
    for name in "ABC":
        cfgs[name] = out / f"{name}.yaml"
        cfgs[name].write_text(yaml.safe_dump(tiny_config(Path(args.config), out / name), sort_keys=False))
    secs = {"A": run(["--config", str(cfgs["A"]), *common], out / "A.log", env)}
    a_dir = one_dir(out / "A")
    a_ck = a_dir / "ckpt/step-2"
    secs["B"] = run(["--config", str(cfgs["B"]), *common, "--resume-from", str(a_ck)], out / "B.log", env)
    warm = out / "C-src/ckpt/step-2"
    warm.mkdir(parents=True)
    for f in a_ck.iterdir():
        if f.name != "trainer_state.pt":
            shutil.copy2(f, warm / f.name)
    secs["C"] = run(["--config", str(cfgs["C"]), *common, "--resume-from", str(warm),
                     "--resume-rollouts", str(a_dir / "rollouts.jsonl")], out / "C.log", env)
    dirs = {"A": a_dir, "B": one_dir(out / "B"), "C": one_dir(out / "C")}
    m = {k: jl(d / "metrics.jsonl") for k, d in dirs.items()}
    ro = {k: jl(d / "rollouts.jsonl") for k, d in dirs.items()}
    ev = {k: jl(d / "eval.jsonl") for k, d in dirs.items()}
    pids = {k: {s: [r["pid"] for r in rows if r["step"] == s] for s in (3, 4)} for k, rows in ro.items()}
    eval_steps = {k: sorted({r["step"] for r in rows}) for k, rows in ev.items()}
    w4 = {k: sha256(d / "ckpt/step-4/model.safetensors") for k, d in dirs.items()}

    def probe_rows(rows, step):
        return [{k: v for k, v in r.items() if k not in TIMING} for r in rows if r["step"] == step]

    a_late = [r for r in m["A"] if r["step"] > 2]
    res = {
        "purpose": "CPU check of scripts/grpo.py --resume-from (exact and warm restart)",
        "config_source": os.path.abspath(args.config), "out": str(out), "threads": args.threads,
        "torch_seed_warm_restart": json.loads((dirs["C"] / "resumed_from.json").read_text()).get("resume_seed"),
        "seconds": {**secs, "total": time.monotonic() - t0},
        "signal_frac_A": [r["signal_frac"] for r in m["A"]],
        "steps": {k: [r["step"] for r in rows] for k, rows in m.items()},
        "lr": {k: [r["lr"] for r in rows] for k, rows in m.items()},
        "eval_steps": eval_steps,
        "prompts_steps_3_4_equal": {k: pids[k] == pids["A"] for k in "BC"},
        "weights_step4_sha256": w4,
        "resumed_from": {k: json.loads((dirs[k] / "resumed_from.json").read_text()) for k in "BC"},
        "metrics_vs_A": {k: compare(a_late, m[k]) for k in "BC"},
        "probe_step4_equal_A": {k: probe_rows(ev[k], 4) == probe_rows(ev["A"], 4) for k in "BC"},
    }
    same_sched = all(m[k] and [r["step"] for r in m[k]] == [3, 4] and [r["lr"] for r in m[k]] == [r["lr"] for r in a_late]
                     and eval_steps[k] == [4] and res["prompts_steps_3_4_equal"][k] for k in "BC")
    exact = all(not v["different"] for v in res["metrics_vs_A"]["B"].values()) and w4["B"] == w4["A"] \
        and res["probe_step4_equal_A"]["B"]
    c_sampler = all(set(SAMPLER_COUNTERS) <= set(v["same"]) for v in res["metrics_vs_A"]["C"].values()) \
        and res["resumed_from"]["C"]["replay"]["max_abs_p_online_diff"] == 0.0
    res["checks"] = {"schedule_prompts_lr_eval_steps_match_A": same_sched,
                     "exact_resume_identical_to_A": exact,
                     "warm_restart_sampler_stats_match_A": c_sampler,
                     "warm_restart_weights_differ_from_A": w4["C"] != w4["A"]}
    res["status"] = "passed" if same_sched and exact and c_sampler else "failed"
    text = json.dumps(res, indent=2) + "\n"
    (out / "cpu-resume-test.json").write_text(text)
    if args.receipt:
        Path(args.receipt).write_text(text)
    print(json.dumps({"status": res["status"], **res["checks"], "seconds": res["seconds"]}, indent=2))
    return 0 if res["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
