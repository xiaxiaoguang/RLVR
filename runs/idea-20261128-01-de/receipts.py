"""Read and cross-check trainer outputs after an arm has exited."""
from collections import defaultdict
import math
from pathlib import Path
from statistics import fmean

import yaml

from common import (
    ARMS, B, BASE, BULK, CODE, G, HEAD, MODEL, RUN, config_path, dataset_path, file_id,
    need, order_path, read_json, read_jsonl,
)


def check_eval(run_dir, eval_dir, schedule):
    expected = {(step, name) for name, steps in schedule.items() for step in steps}
    pids = {name: {r["pid"]: r["n_ops"] for r in read_jsonl(eval_dir / f"{name}.jsonl")} for name in schedule}
    per_round = defaultdict(dict)
    for row in read_jsonl(run_dir / "eval_problems.jsonl"):
        pair = row["step"], row["eval_set"]
        pid = row["pid"]
        need(pair in expected and pid in pids[pair[1]] and pid not in per_round[pair],
             f"unexpected or repeated eval row: {run_dir} {pair} {pid}")
        n_ops = pids[pair[1]][pid]
        need(type(row["correct"]) is bool and type(row["n_correct"]) is int and
             0 <= row["n_correct"] <= n_ops, f"invalid eval score: {pair} {pid}")
        per_round[pair][pid] = (row["correct"], row["n_correct"], row["n_correct"] / n_ops)
    need(set(per_round) == expected, f"missing per-item eval round: {expected - set(per_round)}")
    for (step, name), scores in per_round.items():
        need(scores.keys() == pids[name].keys(), f"missing eval PIDs: {run_dir} step {step} {name}")

    aggregate = {}
    for row in read_jsonl(run_dir / "eval.jsonl"):
        pair = row["step"], row["eval_set"]
        need(pair in expected and row["rollouts"] == pair[0] * B * G, f"wrong aggregate eval step: {pair}")
        if row["depth"] == row["group"] == "all":
            scores = per_round[pair]
            need(pair not in aggregate and row["n"] == len(scores), f"wrong aggregate eval count: {pair}")
            for name, vals in zip(("greedy_acc", "step_score", "step_frac"), zip(*scores.values())):
                need(math.isclose(row[name], fmean(vals), rel_tol=0, abs_tol=1e-12), f"{pair}: {name} mismatch")
            aggregate[pair] = row
    need(set(aggregate) == expected, "missing aggregate eval round")
    return {
        "eval_rounds": len(expected), "eval_items": sum(map(len, per_round.values())),
        "eval_pids_per_round": {name: len(values) for name, values in pids.items()},
        "eval_first": {name: aggregate[(0, name)]["greedy_acc"] for name in schedule},
        "eval_final": {name: aggregate[(steps[-1], name)]["greedy_acc"] for name, steps in schedule.items()},
    }


def check_training(mode, arm, inputs, uuid):
    out = RUN / mode / arm
    paths, training, device = [read_json(out / f"{name}.json") for name in ("paths", "training", "device")]
    cfg = yaml.safe_load(config_path(mode, arm, resolved=True).read_text())
    rc = cfg["rl"]
    steps = rc["steps"]
    run_name = f"rl-{MODEL}-{ARMS[arm][0]}-G{G}-s{cfg['seed']}-{rc['tag']}"
    run_dir = out / run_name
    bulk = BULK / mode / arm
    need(paths == {"config": str(config_path(mode, arm)), "run_dir": str(run_dir), "bulk": str(bulk)},
         f"unexpected output routing: {out}")
    for key in ("ckpt", "rollouts.jsonl"):
        need((run_dir / key).is_symlink() and (run_dir / key).resolve() == bulk / key, f"bad output symlink: {key}")

    actual_cfg = yaml.safe_load((run_dir / "run_config.yaml").read_text())
    actual_cfg.pop("env")
    # git_commit is a placeholder in the resolved config and is filled by the trainer.
    recorded = actual_cfg.pop("git_commit")
    expected = {key: value for key, value in cfg.items() if key != "git_commit"}
    need(recorded == HEAD and expected == actual_cfg, f"actual config mismatch: {out}")
    runtime = read_json(run_dir / "runtime.json")
    need(runtime["device"] == "cuda" and runtime["precision"] == "fp32" and runtime["capability"] == [6, 1]
         and runtime["gpu"] == device["gpu"] == "NVIDIA GeForce GTX 1080 Ti"
         and uuid == runtime["cuda_visible_devices"] == device["cuda_visible_devices"] == training["cuda_visible_devices"]
         and device["device_count"] == 1 and device["capability"] == [6, 1], f"CUDA/Pascal evidence: {out}")
    need(device["driver_uuid"] in (None, uuid, uuid.removeprefix("GPU-")), f"wrong driver device UUID: {out}")
    snap = device["pre_cuda_nvml"]
    need(not any(p["uuid"] == uuid for p in snap["apps"]), f"GPU in use before CUDA initialized: {out}")
    imported = read_json(out / "imports.json")
    modules = imported["modules"]
    need({"scripts.grpo", "rlvr.evaluate", "rlvr.model", "rlvr.grpo", "rlvr.sampler", "rlvr.steps", "rlvr.precision"}
         <= modules.keys(), f"missing module imports: {out}")
    need(imported["cwd"] == str(CODE) and imported["head"] == HEAD, f"unexpected source location: {out}")
    for obj in modules.values():
        need({k: obj[k] for k in ("bytes", "sha256")} == inputs["files"][obj["path"]], f"import identity: {obj}")
    need(training["entry_point"] == f"{modules['scripts.grpo']['path']}:main" and training["head"] == HEAD
         and training["status"] == "passed" and training["mode"] == mode and training["arm"] == arm
         and training["device"] == "cuda" and training["dtype"] == "fp32"
         and training["sampling_steps"] == training["optimizer_steps"] == steps
         and training["base_sha256"] == inputs["files"][str(BASE / "model.safetensors")]["sha256"]
         and training["initial_digest"] == training["final_ref_digest"] != training["final_policy_digest"]
         == training["reloaded_digest"], f"policy/optimizer evidence: {out}")

    saved_steps = sorted({max(1, round(f * steps)) for f in rc["save_at"]} | {steps})
    ckpt = run_dir / "ckpt"
    need({p.name for p in ckpt.iterdir()} == {f"step-{s}" for s in saved_steps}, f"checkpoint schedule: {out}")
    for step in saved_steps:
        at_step = ckpt / f"step-{step}"
        for name in ("model.safetensors", "config.json", "tokenizer.json", "run_config.yaml"):
            need((at_step / name).stat().st_size > 0, f"empty checkpoint asset: {at_step / name}")
    final = ckpt / f"step-{steps}"
    need(training["checkpoint"] == str(final) and training["checkpoint_weights"] == file_id(final / "model.safetensors"),
         f"final weights mismatch: {out}")
    summary = read_json(run_dir / "summary.json")
    expected_summary = {"run_name": run_name, "model_id": MODEL, "base": str(BASE),
                        "dataset": dataset_path(arm).stem, "n_problems": 500, "sampler": "static", "p_init": "none",
                        "seed": cfg["seed"], "tag": rc["tag"], "group_size": G, "prompts_per_step": B,
                        "steps": steps, "rollouts": steps * B * G, "git_commit": HEAD, "ckpt": str(final)}
    need(all(summary[k] == v for k, v in expected_summary.items()), f"summary mismatch: {out}")

    data = {r["pid"]: r for r in read_jsonl(dataset_path(arm))}
    expect = list(read_jsonl(order_path(arm)))[:steps]
    need(list(read_jsonl(out / "sampled-pids.jsonl")) == expect, f"observed sampler differs: {out}")
    metrics = list(read_jsonl(run_dir / "metrics.jsonl"))
    opt = list(read_jsonl(out / "optimizer.jsonl"))
    need(len(metrics) == len(opt) == len(expect) == steps, f"missing step log: {out}")
    rolls = read_jsonl(run_dir / "rollouts.jsonl")
    for i, (row, mr, opt_row) in enumerate(zip(expect, metrics, opt), start=1):
        need(row["step"] == mr["step"] == opt_row["step"] == i and mr["rollouts"] == i * B * G
             and opt_row["state_parameter_count"] > 0, f"noncontinuous step log: {out} {i}")
        need(mr["sec_rollout"] > 0 and mr["sec_update"] > 0 and
             all(math.isfinite(x) for x in mr.values() if type(x) in (int, float)), f"invalid metric: {out} {i}")
        if mode == "smoke":
            need(opt_row["gradients_finite"] and opt_row["parameters_and_state_finite"] and
                 opt_row["adam_steps"] == [i] and opt_row["gradient_tensors"] > 0, f"invalid smoke update: {out} {i}")
        rewards, lengths, mixed = [], [], 0
        for pid in row["pids"]:
            rec = next(rolls, None)
            need(rec is not None and rec["pid"] == pid and rec["step"] == i and
                 all(rec[k] == data[pid][k] for k in ("depth", "group", "str_len")), f"rollout identity: {out} {i} {pid}")
            r, lens = rec["rewards"], rec["lens"]
            need(len(r) == len(lens) == len(rec["completions"]) == G and all(x in (0, 1) for x in r)
                 and all(type(x) is int and 0 < x <= rc["max_new_tokens"] for x in lens), f"rollout contents: {out} {i}")
            rewards.extend(r)
            lengths.extend(lens)
            mixed += min(r) != max(r)
        need(fmean(rewards) == mr["mean_reward"] and fmean(lengths) == mr["mean_len"] and
             mixed / B == mr["signal_frac"], f"rollout metric mismatch: {out} {i}")
    need(next(rolls, None) is None, f"extra rollout rows: {out}")

    eval_dir = Path(cfg["paths"]["data"]) / "eval" / cfg["eval"]["version"]
    evaluations = check_eval(run_dir, eval_dir, inputs["schedules"][mode])
    need(evaluations["eval_first"] == {k: v["all"] for k, v in summary["eval_first"].items()} and
         evaluations["eval_final"] == {k: v["all"] for k, v in summary["eval_final"].items()}, f"eval summary: {out}")
    return {
        "path": str(run_dir), "summary": file_id(run_dir / "summary.json"), "checkpoint": str(final),
        "checkpoint_weights": training["checkpoint_weights"], "steps": steps, "rollouts": steps * B * G,
        "rollout_seconds_by_step": [r["sec_rollout"] for r in metrics],
        "update_seconds_by_step": [r["sec_update"] for r in metrics],
        "eval_seconds": summary["eval_minutes"] * 60, "device": uuid, **evaluations,
    }
