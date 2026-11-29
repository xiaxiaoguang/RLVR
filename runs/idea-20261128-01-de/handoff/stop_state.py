"""Read-only stop-state check of the interrupted formal D/E run (stdlib only; CPU).

    python3 runs/idea-20261128-01-de/handoff/stop_state.py [--run runs/idea-20261128-01-de] [--out stop-state.json]

Derives, per arm, from the run's own files: last trained step (metrics.jsonl, sampled-pids.jsonl,
optimizer.jsonl, rollouts.jsonl if present), sampled order vs order/expected-{arm}.jsonl, every eval
step with record counts per eval set vs the frozen table sizes, the last complete eval per set,
checkpoints on disk (if present), the last log lines, and the settled GPU ledger.
"""
import argparse
import collections
import json
import os
from pathlib import Path
import re

ARMS = {"D": "rl-pt-tree-mix-cf0.0035-s0-matched_p_shallow-G8-s0-de-d",
        "E": "rl-pt-tree-mix-cf0.0035-s0-matched_p_deep-G8-s0-de-e"}
EVAL_COUNTS = {"E1": 1200, "E2": 1800, "E3": 900, "E4": 800, "probe": 575}
CKPT_FILES = {"config.json", "generation_config.json", "model.safetensors", "run_config.yaml", "tokenizer.json"}


def jl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def arm_state(run: Path, arm: str, name: str) -> dict:
    arm_dir, run_dir = run / "formal" / arm, run / "formal" / arm / name
    metrics = jl(run_dir / "metrics.jsonl")
    sampled = jl(arm_dir / "sampled-pids.jsonl")
    opt = jl(arm_dir / "optimizer.jsonl")
    expected = jl(run / "order" / f"expected-{arm}.jsonl")
    m_steps = [r["step"] for r in metrics]
    out = {
        "metrics_steps": [m_steps[0], m_steps[-1]], "metrics_contiguous": m_steps == list(range(1, len(m_steps) + 1)),
        "sampled_steps": len(sampled), "sampled_match_expected_prefix": sampled == expected[:len(sampled)],
        "optimizer_steps": len(opt), "last_trained_step": m_steps[-1],
        "last_metrics": {k: metrics[-1][k] for k in ("step", "mean_reward", "entropy", "signal_frac", "lr")},
    }
    rollouts = run_dir / "rollouts.jsonl"
    if rollouts.exists():
        c = collections.Counter(json.loads(line)["step"] for line in open(rollouts))
        out["rollouts"] = {"rows": sum(c.values()), "steps": [min(c), max(c)], "all_steps_64_rows": all(v == 64 for v in c.values())}
    counts = collections.defaultdict(dict)
    for r in jl(run_dir / "eval.jsonl"):
        if r.get("depth") == "all" and not r.get("aggregation") and "func" not in r:
            counts[r["step"]][r["eval_set"]] = r["n"]
    per_item = collections.Counter((r["step"], r["eval_set"]) for r in jl(run_dir / "eval_problems.jsonl"))
    complete = {s: [k for k, n in sets.items() if n == EVAL_COUNTS[k] and per_item[(s, k)] == n]
                for s, sets in sorted(counts.items())}
    out["eval_steps"] = {str(s): sorted(v) for s, v in complete.items()}
    out["eval_incomplete"] = [f"{s}:{k}" for s, sets in counts.items() for k in sets if k not in complete[s]]
    out["last_complete_eval"] = {k: max((s for s, v in complete.items() if k in v), default=None) for k in EVAL_COUNTS}
    ck = run_dir / "ckpt"
    if ck.exists():
        steps = sorted(int(p.name.split("-")[1]) for p in ck.iterdir() if p.name.startswith("step-"))
        full = [s for s in steps if {f.name for f in (ck / f"step-{s}").iterdir()} >= CKPT_FILES]
        out["checkpoints"] = steps
        out["checkpoints_complete"] = full
        out["last_checkpoint"] = max(full) if full else None
        out["last_checkpoint_weights_bytes"] = os.path.getsize(ck / f"step-{max(full)}" / "model.safetensors") if full else None
    log = (run / f"formal-{arm}.log").read_text(errors="replace").replace("\r", "\n").splitlines()
    train = [line for line in log if re.match(r"^step \d+/500 ", line)]
    evals = [i for i, line in enumerate(log) if line.startswith("[eval step")]
    tail_probe = [line for line in log[(evals[-1] + 1) if evals else 0:] if line.startswith("[probe greedy]")]
    out["log"] = {"last_train_line": train[-1] if train else None, "last_eval_line": log[evals[-1]] if evals else None,
                  "probe_in_progress_at_stop": tail_probe[-1] if tail_probe else None}
    last_ck = out.get("last_checkpoint")
    if last_ck is not None:
        out["records_after_last_checkpoint"] = {
            "train_steps": [last_ck + 1, m_steps[-1]] if m_steps[-1] > last_ck else None,
            "sampled_steps": [last_ck + 1, len(sampled)] if len(sampled) > last_ck else None,
            "eval_steps": [s for s in complete if s > last_ck]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(Path(os.path.abspath(__file__)).parents[1]))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run = Path(args.run)
    acc = json.loads((run / "accounting.json").read_text())
    fc = json.loads((run / "forecast.json").read_text())
    formal = acc["attempts"]["formal"]
    res = {"arms": {arm: arm_state(run, arm, name) for arm, name in ARMS.items()},
           "ledger": {"cap_seconds": acc["cap_seconds"], "charged_gpu_seconds": acc["charged_gpu_seconds"],
                      "remaining_gpu_seconds": acc["remaining_gpu_seconds"],
                      "smoke_charged": acc["attempts"]["smoke"]["charged_seconds"],
                      "formal_state": formal["state"], "formal_budget": formal["budget_seconds"],
                      "formal_charged": formal["charged_seconds"], "formal_failures": formal["failures"],
                      "formal_returncodes": {a: s.get("returncode") for a, s in formal["arms"].items()}},
           "forecast_at_launch": {"required_formal_gpu_seconds": fc["required_formal_gpu_seconds"],
                                  "remaining_after_smokes_seconds": fc["remaining_after_smokes_seconds"],
                                  "margin_seconds": fc["remaining_after_smokes_seconds"] - fc["required_formal_gpu_seconds"]}}
    text = json.dumps(res, indent=1) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
