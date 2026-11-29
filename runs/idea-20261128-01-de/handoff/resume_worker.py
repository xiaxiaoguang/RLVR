"""One arm of the resumed formal run: scripts/grpo.py --resume-from, observed at the original boundaries.

Started by resume.py inside cutoff.py (own process group) with CUDA_VISIBLE_DEVICES=<one GPU UUID>:
    python resume_worker.py D GPU-... --config handoff/rendered/resume-D.yaml \
        --resume-from runs/idea-20261128-01-de/formal/D/<run>/ckpt/step-350 \
        --resume-rollouts runs/idea-20261128-01-de/formal/D/<run>/rollouts.jsonl \
        --out runs/idea-20261128-01-de/resume/D --bulk <DATA_ROOT>/runs/idea-20261128-01-de/resume/D

Checks, like the original worker.py: every sampler draw made in this process equals
order/expected-{arm}.jsonl; the policy is loaded from the resume checkpoint and the KL reference from
the frozen base, both fp32 on the assigned CUDA device; the reference never changes; the final checkpoint
reloads to the final policy. Writes sampled-pids.jsonl (steps N+1..500), optimizer.jsonl, device.json,
paths.json and training.json into --out. New checkpoints carry trainer_state.pt for stateful continuation.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(os.path.abspath(__file__)).parent
RUN = HERE.parent
ROOT = RUN.parents[1]


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def jl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def append(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj, separators=(",", ":")) + "\n")


def write(path, obj):
    with open(path, "x") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(model):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def observed_sampler(base_cls, expected, pool, start, log_path, *, initial_step=0):
    """Sampler subclass that checks every draw against the frozen order and logs draws after `start`."""
    count = {"n": initial_step}

    class Observed(base_cls):
        def sample(self, b):
            idx = super().sample(b)
            n = count["n"]
            row = {"step": n + 1, "pids": [pool[k] for k in idx]}
            need(n < len(expected) and row == expected[n], f"sampler sequence mismatch at step {n + 1}")
            if n + 1 > start and log_path is not None:
                append(log_path, row)
            count["n"] += 1
            return idx

    return Observed, count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["D", "E"])
    ap.add_argument("uuid")
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume-from", required=True)
    ap.add_argument("--resume-step", type=int, required=True)
    ap.add_argument("--resume-rollouts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bulk", required=True)
    ap.add_argument("--allow-any-gpu", action="store_true")
    args = ap.parse_args()
    started = time.monotonic()
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == args.uuid and args.uuid.startswith("GPU-"), "wrong GPU mask")
    sys.path.insert(0, str(ROOT))
    import torch
    from scripts import grpo

    torch.set_num_threads(1)
    need(torch.cuda.is_available() and torch.cuda.device_count() == 1, "assigned CUDA device unavailable")
    prop = torch.cuda.get_device_properties(0)
    is_1080ti = (prop.major, prop.minor) == (6, 1) and "1080 Ti" in prop.name
    need(is_1080ti or args.allow_any_gpu, f"protocol requires a GTX 1080 Ti (sm_61), got {prop.name}")
    out, bulk = Path(os.path.abspath(args.out)), Path(os.path.abspath(args.bulk))
    overrides = [f"paths.runs={out}"]
    cfg = grpo.rl_config(args.config, overrides)
    steps, start = cfg["rl"]["steps"], args.resume_step
    run_dir = out / grpo.run_name_for(cfg)
    base = Path(os.path.abspath(grpo.resolve(cfg["rl"]["base"])))
    resume_from = Path(os.path.abspath(args.resume_from))
    out.mkdir(parents=True, exist_ok=False)
    bulk.mkdir(parents=True, exist_ok=False)
    run_dir.mkdir()
    (bulk / "ckpt").mkdir()
    (bulk / "rollouts.jsonl").touch(exist_ok=False)
    (run_dir / "ckpt").symlink_to(bulk / "ckpt", target_is_directory=True)
    (run_dir / "rollouts.jsonl").symlink_to(bulk / "rollouts.jsonl")
    write(out / "paths.json", {"config": os.path.abspath(args.config), "run_dir": str(run_dir), "bulk": str(bulk),
                               "resume_from": str(resume_from), "resume_step": start,
                               "resume_rollouts": os.path.abspath(args.resume_rollouts)})
    write(out / "device.json", {"host": os.uname().nodename, "pid": os.getpid(), "pgid": os.getpgrp(), "arm": args.arm,
                                "cuda_visible_devices": args.uuid, "gpu": prop.name, "capability": [prop.major, prop.minor],
                                "is_gtx_1080_ti": is_1080ti, "torch": str(torch.__version__),
                                "cuda_runtime": torch.version.cuda})

    expected = jl(RUN / "order" / f"expected-{args.arm}.jsonl")
    pool = [r["pid"] for r in jl(cfg["data"]["dataset"])]
    loads, initial = [], []
    opt_steps = {"n": 0}
    orig_load, orig_sampler, orig_adamw = grpo.load_model, grpo.ProblemSampler, torch.optim.AdamW
    initial_step = start if (resume_from / grpo.TRAINER_STATE).is_file() else 0
    Sampler, sampled = observed_sampler(orig_sampler, expected, pool, start, out / "sampled-pids.jsonl",
                                        initial_step=initial_step)

    def load(path, device):
        model, tok = orig_load(path, device)
        need(all(p.is_cuda and p.dtype == torch.float32 for p in model.parameters()), "expected CUDA fp32 parameters")
        loads.append((Path(os.path.abspath(path)), model))
        initial.append(digest(model))
        return model, tok

    class ObservedAdamW(orig_adamw):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.register_step_post_hook(self.observe)

        def observe(self, opt, a, kw):
            opt_steps["n"] += 1
            adam = sorted({int(s["step"]) for s in self.state.values()})
            append(out / "optimizer.jsonl", {"step": start + opt_steps["n"], "state_parameter_count": len(self.state),
                                             "adam_steps": adam})

    grpo.load_model, grpo.ProblemSampler, torch.optim.AdamW = load, Sampler, ObservedAdamW
    try:
        summary = grpo.main(["--config", args.config, "--device", "cuda", "--save-trainer-state",
                             "--resume-from", str(resume_from), "--resume-step", str(start),
                             "--resume-rollouts", args.resume_rollouts, *overrides])
        torch.cuda.synchronize(0)
    finally:
        grpo.load_model, grpo.ProblemSampler, torch.optim.AdamW = orig_load, orig_sampler, orig_adamw
    need(sampled["n"] == steps and opt_steps["n"] == steps - start,
         f"missing steps: sampled {sampled['n']}, optimizer {opt_steps['n']}")
    need([p for p, _ in loads] == [resume_from, base], f"unexpected model loads: {[str(p) for p, _ in loads]}")
    policy, ref = loads[0][1], loads[1][1]
    need(digest(ref) == initial[1] and all(not p.requires_grad for p in ref.parameters()), "reference changed")
    final = Path(summary["ckpt"])
    reloaded, _ = orig_load(final, "cpu")
    policy_digest = digest(policy)
    need(digest(reloaded) == policy_digest, "final checkpoint does not reload the final policy")
    write(out / "training.json", {
        "status": "passed", "arm": args.arm, "resume_from": str(resume_from), "resume_step": start, "steps": steps,
        "sampled_steps_checked": sampled["n"] - initial_step, "optimizer_steps": opt_steps["n"],
        "resume_weights_sha256": sha256(resume_from / "model.safetensors"), "base_sha256": sha256(base / "model.safetensors"),
        "final_checkpoint": str(final), "final_weights_sha256": sha256(final / "model.safetensors"),
        "final_policy_digest": policy_digest, "summary": str(run_dir / "summary.json"),
        "worker_seconds": time.monotonic() - started})


if __name__ == "__main__":
    main()
