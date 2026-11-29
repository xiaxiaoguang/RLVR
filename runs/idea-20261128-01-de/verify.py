"""Independent, read-only CPU acceptance for data, schedule and execution receipts."""
import argparse
from collections import Counter
from fractions import Fraction
import math
import os
from pathlib import Path
import sys
from statistics import fmean, pstdev

import numpy as np
import pyarrow.parquet as pq
import yaml

from common import (
    ARMS, B, BASE, BULK, CAP, CODE, ENV, EVAL_COUNTS, EVAL_ROOT, EXT, FORMAL_STEPS, FROZEN_DIFFS, G, HANDOFF,
    HEAD, LABELS, MODEL, OLD, PRIOR, PROVEN, REFERENCE_CONFIG, RUN, SHUTDOWN, SMOKE_CAP, TASK_CONFIG,
    config_path, dataset_path, file_id, git, imports_receipt, need, order_path, read_json, read_jsonl, spec_path, trainer,
    validate_identities,
)
from control import allocation, overlap, policy_checks, require_idle, select_cards, total_charged
from forecast import estimate
from receipts import check_training
from rlvr.config import load_config, task_and_splits
from rlvr.sampler import ProblemSampler
from rlvr.steps import first_error
from rlvr.tokenizer import CharTokenizer


def config_diff(a, b, prefix=""):
    result = set()
    for key in a.keys() | b.keys():
        name = f"{prefix}{key}"
        if key not in a or key not in b:
            result.add(name)
        elif isinstance(a[key], dict) and isinstance(b[key], dict):
            result.update(config_diff(a[key], b[key], f"{name}."))
        elif a[key] != b[key]:
            result.add(name)
    return result


def verify_configs(inputs, grpo):
    ref = grpo.rl_config(str(REFERENCE_CONFIG), [])
    recipe = yaml.safe_load((BASE / "run_config.yaml").read_text())
    cfg_task = load_config(TASK_CONFIG)
    for section in ("task", "splits", "model"):
        need(ref[section] == recipe[section] == cfg_task[section], f"checkpoint recipe differs in {section}")
    formal = {}
    for arm in ARMS:
        cfg = grpo.rl_config(str(config_path("formal", arm)), [])
        rc, dc, ec = cfg["rl"], cfg["data"], cfg["eval"]
        need(config_diff(cfg, ref) == FROZEN_DIFFS, f"{arm} formal changes: {config_diff(cfg, ref)}")
        need(cfg == yaml.safe_load(config_path("formal", arm, resolved=True).read_text()), f"{arm} resolved formal")
        need(Path(dc["dataset"]) == dataset_path(arm) and Path(cfg["paths"]["runs"]) == RUN / "formal" / arm
             and rc["tag"] == f"de-{arm.lower()}", f"{arm} config arm routing")
        need(cfg["seed"] == 0 and rc["steps"] == FORMAL_STEPS and (rc["prompts_per_step"], rc["group_size"]) == (B, G)
             and Path(rc["base"]) == BASE and (dc["sampler"], dc["order"], dc["p_init_labels"]) == ("static", "shuffle", False)
             and rc["max_new_tokens"] == ec["max_new_tokens"] == 768 and ec["batch_size"] == 2 and ec["pass_k_samples"] == 0
             and rc["log_completions"] and rc["log_eval_problems"] and rc["log_every"] == 1 and rc["save_final"]
             and [round(FORMAL_STEPS * f) for f in rc["save_at"]] == list(range(50, FORMAL_STEPS+1, 50)),
             f"{arm} changes the fixed experiment setup")
        need(Path(cfg["paths"]["data"]) == EVAL_ROOT and ec["version"] == "v1" and rc["eval_every"] == 50
             and rc["probe_every"] == 25 and rc["eval_sets"] == list(EVAL_COUNTS)[:-1] and rc["probe_set"] == "probe",
             f"{arm} formal evaluation mismatch")
        tiny = grpo.rl_config(str(config_path("smoke", arm)), [])
        need(tiny == yaml.safe_load(config_path("smoke", arm, resolved=True).read_text()) and
             config_diff(tiny, cfg) == {"paths.data", "paths.runs", "rl.tag", "rl.steps", "rl.eval_sets"}
             and tiny["rl"]["steps"] == 2 and tiny["rl"]["eval_sets"] == []
             and Path(tiny["paths"]["data"]) == RUN / "tiny-data" and Path(tiny["paths"]["runs"]) == RUN / "smoke" / arm,
             f"{arm} smoke changes the fixed training setup")
        formal[arm] = cfg
    need(config_diff(formal["D"], formal["E"]) == FROZEN_DIFFS, "D/E config mismatch")
    schedule = {name: list(range(0, 501, 25 if name == "probe" else 50)) for name in EVAL_COUNTS}
    need(inputs["schedules"] == {"formal": schedule, "smoke": {"probe": [0, 2]}}, "frozen evaluation schedule")
    modules = (
        "scripts/grpo.py", "rlvr/config.py", "rlvr/evaluate.py", "rlvr/grpo.py", "rlvr/model.py",
        "rlvr/sampler.py", "rlvr/steps.py", "rlvr/precision.py", "rlvr/io.py", "rlvr/tree_task.py",
    )
    need(not git("diff", "--name-only", PROVEN, HEAD, "--", *modules), "core code differs from proven trainer")
    return cfg_task


def verify_eval(inputs, task, splits):
    prior = read_json(PRIOR / "inputs.json")["eval"]
    eval_dir = EVAL_ROOT / "eval/v1"
    need({p.stem for p in eval_dir.glob("*.jsonl")} == set(EVAL_COUNTS) | {"calib"}, "eval directory identity")
    pids = set()
    for name, count in EVAL_COUNTS.items():
        path = eval_dir / f"{name}.jsonl"
        got = file_id(path)
        need(got == {k: prior[name][k] for k in got} and prior[name]["n"] == count and
             inputs["eval"][name] == {"path": str(path), "n": count, **got}, f"frozen evaluation: {path}")
        rows = list(read_jsonl(path))
        need(len(rows) == count, f"frozen evaluation count: {path}")
        for row in rows:
            p = task.from_dict(row)
            need(p.pid not in pids and splits.pool_of(p.pid) == "eval" and splits.has_heldout(p) == (name == "E4"),
                 f"frozen evaluation PID: {name} {p.pid}")
            pids.add(p.pid)
    probe = eval_dir / "probe.jsonl"
    tiny = RUN / "tiny-data/eval/v1/probe.jsonl"
    need(tiny.read_bytes() == b"".join(probe.read_bytes().splitlines(keepends=True)[:2]), "smoke probe source differs")
    need(set(tiny.parent.glob("*.jsonl")) == {tiny}, "unexpected smoke eval sets on disk")
    return pids | {r["pid"] for r in read_jsonl(eval_dir / "calib.jsonl")}


def stats_match(summary, vals, context):
    a = sorted(vals)
    expected = dict(zip(
        ("min", "p05", "median", "p95", "max", "mean", "std_population"),
        [*np.percentile(a, [0, 5, 50, 95, 100]), fmean(a), pstdev(a)],
    ))
    need(summary.keys() == expected.keys() and all(
        math.isclose(summary[k], v, abs_tol=1e-12) for k, v in expected.items()), f"covariate summary: {context}")


def verify_datasets(task, splits, eval_pids, inputs):
    labels = pq.read_table(LABELS / f"{MODEL}.parquet").to_pylist()
    by_pid = {l["pid"]: l for l in labels}
    need(len(by_pid) == len(labels) == 45_000, "merged label PID count")
    pool = {}
    cells = {(d, g): a for a, (_, d, g) in ARMS.items()}
    eligible = {arm: {} for arm in ARMS}
    exclusions = {arm: Counter() for arm in ARMS}
    id_keys = ("task_fingerprint", "depth", "group", "str_len", "funcs", "origin",
               "n_ops", "n_binary", "n_ternary", "shape_id", "max_live_values")
    for source, n in ((OLD, 40_000), (EXT, 5_000)):
        rows = list(read_jsonl(source))
        need(len(rows) == n, f"candidate count mismatch: {source}")
        for row in rows:
            pid = row["pid"]
            need(pid not in pool and pid not in eval_pids and row["origin"] == "pilot", f"candidate PID/origin: {pid}")
            pool[pid] = row
            label = by_pid[pid]
            need(label["model_id"] == MODEL and type(label["skippable"]) is bool and
                 all(label[k] == row[k] for k in id_keys), f"label identity: {pid}")
            arm = cells.get((row["depth"], row["group"]))
            if arm is None:
                continue
            exclusions[arm]["candidates"] += 1
            p = label["p_hat_relabel"]
            if label["skippable"]:
                exclusions[arm]["skippable"] += 1
            elif p is None:
                exclusions[arm]["missing_relabel_among_non_skippable"] += 1
            elif not 0.4 <= p <= 0.6:
                exclusions[arm]["outside_range_among_non_skippable"] += 1
            else:
                eligible[arm][pid] = row
    need(set(pool) == set(by_pid), "candidate and label PID sets differ")
    need([len(eligible[a]) for a in ARMS] == [914, 626], "eligible hit count differs")

    e_counts = Counter(r["str_len"] for r in eligible["E"].values())
    raw = {n: Fraction(count * 500, len(eligible["E"])) for n, count in e_counts.items()}
    base = {n: math.floor(r) for n, r in raw.items()}
    winners = sorted(raw, key=lambda n: (base[n] - raw[n], n))[:500 - sum(base.values())]
    quota = {n: base[n] + int(n in winners) for n in base}
    need(quota == dict(zip(range(6, 11), [102, 104, 98, 104, 92])), f"common length quotas differ: {quota}")
    expect_quota = {str(k): v for k, v in quota.items()}
    summary = read_json(RUN / "data-summary.json")
    need(summary["length_quotas"] == expect_quota and summary["length_reference"] == "E"
         and summary["dataset_seed"] == summary["rl_seed"] == 0 and inputs["task_fingerprint"] == task.fingerprint,
         "dataset summary provenance")
    tok = CharTokenizer.load(BASE / "tokenizer.json")
    seen = set()
    for arm, (ds_name, depth, group) in ARMS.items():
        spec = yaml.safe_load(spec_path(arm).read_text())
        need(spec == {"name": ds_name, "model_id": MODEL, "n": 500, "seed": 0, "pool_origin": ["pilot"],
                      "p_label": "relabel", "cells": [{"depth": depth, "group": group, "frac": 1.0,
                                                      "p_range": [0.4, 0.6]}],
                      "match_covariates": ["str_len"], "sampler": "static"}, f"{arm} spec")
        dataset = dataset_path(arm)
        need(dataset.resolve() == BULK / "datasets" / dataset.name, f"{arm} dataset disk")
        rows = list(read_jsonl(dataset))
        pids = [r["pid"] for r in rows]
        need(len(pids) == len(set(pids)) == 500 and not (set(pids) & (seen | eval_pids)), f"{arm} PID overlap")
        need(Counter(r["str_len"] for r in rows) == quota, f"{arm} length composition")
        seen.update(pids)
        # Independent reconstruction uses source dicts, exact rational quotas and NumPy only.
        rng = np.random.default_rng(0)
        drawn = []
        for n, k in sorted(quota.items()):
            stratum = sorted(p for p, r in eligible[arm].items() if r["str_len"] == n)
            drawn.extend(stratum[i] for i in rng.choice(len(stratum), k, replace=False))
        need(pids == [drawn[i] for i in rng.permutation(len(drawn))], f"{arm} seed-0 dataset draw or file order")
        for row in rows:
            pid = row["pid"]
            label = by_pid[pid]
            need(row == {**eligible[arm][pid], **{k: label[k] for k in (
                "skippable", "p_hat", "p_hat_relabel", "k_relabel", "n_correct_relabel")}, "label_source": label["source"]},
                f"{arm} differs from frozen source: {pid}")
            p = task.from_dict(row)
            need(splits.pool_of(p.pid) == "rl" and not splits.has_heldout(p) and not task.is_skippable(p)
                 and label["k_relabel"] > 0 and label["n_correct_relabel"]/label["k_relabel"] == row["p_hat_relabel"],
                 f"{arm} ineligible tree or relabel accounting: {pid}")
        sampler = ProblemSampler([depth] * len(rows), seed=0, total=FORMAL_STEPS * B)
        order = list(read_jsonl(order_path(arm)))
        need(len(order) == FORMAL_STEPS, f"{arm} expected order count")
        for step, sample in enumerate(order, start=1):
            need(sample == {"step": step, "pids": [pids[i] for i in sampler.sample(B)]}, f"{arm} sequence step {step}")
        arm_sum = summary["arms"][arm]
        need(arm_sum["spec"] == spec and arm_sum["dataset_id"] == file_id(dataset)
             and arm_sum["dataset"] == str(dataset), f"{arm} dataset summary identity")
        composition = arm_sum["composition"]
        need(composition["n"] == 500 and composition["by_str_len"] == expect_quota
             and composition["by_group"] == {group: 500} and composition["by_depth"] == {str(depth): 500}
             and composition["unique_combos"] == len({(r["shape_id"], tuple(r["funcs"])) for r in rows}),
             f"{arm} composition summary")
        expected_exclusions = dict(exclusions[arm])
        n_cell = expected_exclusions["candidates"]
        n_eligible = len(eligible[arm])
        expected_exclusions.update(skippable_share=expected_exclusions["skippable"]/n_cell,
                                   eligible=n_eligible, excluded_total=n_cell-n_eligible,
                                   excluded_share=(n_cell-n_eligible)/n_cell,
                                   eligible_by_length=dict(Counter(str(r["str_len"]) for r in eligible[arm].values())))
        need(arm_sum["exclusions"] == expected_exclusions, f"{arm} excluded shares")
        p_vals = [r["p_hat_relabel"] for r in rows]
        stats_match(arm_sum["p_hat_relabel"], p_vals, f"{arm} relabel pass rates")
        need(arm_sum["relabel_frequencies"] == dict(Counter(map(str, p_vals))), f"{arm} relabel histogram")
        for col in ("n_ops", "n_binary", "n_ternary", "max_live_values"):
            stats_match(arm_sum["covariates"][col], [r[col] for r in rows], f"{arm} {col}")
        stats_match(arm_sum["covariates"]["prompt_tokens_with_bos"],
                    [len(tok.encode(task.format_prompt(task.from_dict(r)), add_bos=True)) for r in rows],
                    f"{arm} checkpoint tokenizer prompt length")
    return quota


def verify_probe(arm, task):
    out = RUN / "smoke" / arm
    probe = [task.from_dict(r) for r in read_jsonl(RUN / "tiny-data/eval/v1/probe.jsonl")]
    rd = Path(read_json(out / "paths.json")["run_dir"])
    batch = read_json(out / "probe-batch-check.json")
    pids = [p.pid for p in probe]
    need(batch["pids"] == pids and batch["tokens"]["1"] == batch["tokens"]["2"], f"{arm} probe greedy parity")
    tokeniser = CharTokenizer.load(BASE / "tokenizer.json")
    actual = {(r["step"], r["pid"]): r for r in read_jsonl(rd / "eval_problems.jsonl")}
    for step in (0, 2):
        rows = read_json(out / f"probe-step-{step}.json")
        need([r["pid"] for r in rows] == pids, f"{arm} probe evidence: step {step}")
        for i, (p, row) in enumerate(zip(probe, rows)):
            text = row["completion"]
            score = first_error(task, p, text)
            need(score == (row["err_type"], row["err_step"], row["n_correct"])
                 and (task.reward(text, p) == 1) == row["correct"], f"{arm} probe scoring mismatch")
            logged = actual[(step, p.pid)]
            need(all(logged[k] == row[k] for k in ("eval_set", "err_type", "err_step", "n_correct", "correct")),
                 f"{arm} probe record mismatch: {step} {p.pid}")
            if step == 2:
                need(text == tokeniser.decode(batch["tokens"]["2"][i]), f"{arm} final checkpoint probe replay")


def verify_cpu_cutoff(controls):
    """The CPU receipt must describe the same guardian the smoke and formal jobs launch."""
    entry = controls["cutoff_entry"]
    ident = file_id(RUN / "cutoff.py")
    need(entry["path"] == str(RUN / "cutoff.py") and entry["sha256"] == ident["sha256"]
         and entry["bytes"] == ident["bytes"], "CPU cutoff entry identity")
    need(read_json(RUN / "runner.json")[entry["path"]] == ident, "runner cutoff identity")
    need(os.path.samefile(entry["interpreter"], sys.executable), "CPU cutoff interpreter")
    need(entry["signal"] == "TERM" and entry["kill_after"] == "5s", "cutoff signal contract")
    need(entry["argv_contract"] == [entry["interpreter"], entry["path"], "--signal=TERM", "--kill-after=5s"],
         "cutoff argv contract")
    need(controls["normal_exit_code"] == 0 and controls["normal_group_gone"] is True, "normal exit cleanup")
    hard = controls["hard_deadline"]
    need(hard["supervisor_signaled"] is False and hard["observation_limit_seconds"] == 7
         and hard["kill_after_seconds"] == 5 and hard["groups_overlapped"] is True, "cutoff observation contract")
    need(hard["pre_mono"] < hard["cutoff_mono"] <= hard["mid_mono"] < hard["post_mono"], "cutoff clock order")
    need(hard["post_mono"] - hard["cutoff_mono"] <= 7, "cutoff outside the cleanup window")
    need(math.isclose(hard["finished_seconds_after_cutoff"], hard["post_mono"] - hard["cutoff_mono"], abs_tol=1e-6),
         "cutoff timing receipt")
    need(set(hard["arms"]) == set(ARMS) and set(controls["hard_deadline_exit_codes"]) == set(ARMS), "cutoff arms")
    for arm, row in hard["arms"].items():
        exit_code = controls["hard_deadline_exit_codes"][arm]
        need(row["exit_code"] == exit_code and exit_code in (124, 137, -9), f"{arm} cutoff exit")
        need(row["pre"]["mono"] < hard["cutoff_mono"] <= row["mid"]["mono"], f"{arm} cutoff clock")
        need(len(row["pre"]["members"]) >= 3, f"{arm} group did not overlap")
        need(all(member["pgid"] == row["pgid"] and member["state"] != "Z" for member in row["pre"]["members"]),
             f"{arm} pre states")
        need(any(member["pid"] == row["pgid"] and "cutoff.py" in member["cmdline"] for member in row["pre"]["members"]),
             f"{arm} leader is not the local cutoff")
        ignorer = [member for member in row["pre"]["members"]
                   if "SIG_IGN" in member["cmdline"] and member["pid"] != row["pgid"]]
        need(len(ignorer) == 1, f"{arm} missing SIGTERM-ignoring descendant")
        need(any(member["pid"] == ignorer[0]["pid"] and member["state"] != "Z" for member in row["mid"]["members"]),
             f"{arm} ignorer died before the reserved kill")
        need(row["post"]["members"] == [] and row["post"]["mono"] - hard["cutoff_mono"] <= 7,
             f"{arm} descendants remained")
    limited = controls["log_limit"]
    need(limited["supervisor_signaled"] is False and limited["supervisor_stopped"] is True
         and limited["supervisor_state"] == "T" and limited["file_size_limit_bytes"] == 96
         and limited["observation_limit_seconds"] == 7, "log-limit observation contract")
    need(limited["pre_mono"] < limited["cutoff_mono"] < limited["post_mono"], "log-limit clock order")
    need(limited["post_mono"] - limited["cutoff_mono"] <= 7, "log-limit descendants outlived the window")
    need(math.isclose(limited["finished_seconds_after_cutoff"], limited["post_mono"] - limited["cutoff_mono"],
                      abs_tol=1e-6), "log-limit timing receipt")
    need(set(limited["arms"]) == set(limited["exit_codes"]) == set(ARMS), "log-limit arms")
    for arm, row in limited["arms"].items():
        need(limited["exit_codes"][arm] == 137, f"{arm} log-limit exit")
        need(limited["log_bytes"][arm] <= 96, f"{arm} log-limit file grew past the quota")
        need(row["pre"]["mono"] < limited["cutoff_mono"], f"{arm} log-limit snapshot was late")
        need(len(row["pre"]["members"]) >= 3, f"{arm} log-limit group was not ready")
        need(any(member["pid"] == row["pgid"] and "cutoff.py" in member["cmdline"] for member in row["pre"]["members"]),
             f"{arm} log-limit leader is not the local cutoff")
        ignorer = [member for member in row["pre"]["members"]
                   if "SIG_IGN" in member["cmdline"] and member["pid"] != row["pgid"]]
        need(len(ignorer) == 1 and row["post"]["members"] == [], f"{arm} log-limit group was not cleared")


def assert_production_cutoff(argv, arm, uuid):
    entry = read_json(RUN / "control-tests.json")["cutoff_entry"]
    need(os.path.samefile(argv[0], entry["interpreter"]) and argv[1:4] == entry["argv_contract"][1:],
         f"{arm} cutoff command differs from the CPU-tested guardian")
    need(argv[4].endswith("s") and 0 < float(argv[4][:-1]) <= SMOKE_CAP - SHUTDOWN, f"{arm} cutoff duration")
    need(argv[5:] == ["uv", "run", "--project", str(ENV), "--frozen", "--offline", "--no-sync",
                      "python", str(RUN / "worker.py"), "smoke", arm, uuid], f"{arm} worker command")


def verify_smokes(inputs, task):
    ledger = read_json(RUN / "accounting.json")
    used = total_charged(ledger)
    need(ledger["charged_gpu_seconds"] == used and ledger["remaining_gpu_seconds"] == CAP-used, "ledger arithmetic")
    smoke = ledger["attempts"]["smoke"]
    need(smoke == read_json(RUN / "smoke-status.json") and smoke["state"] == "passed" and smoke["failures"] == []
         and (RUN / "smoke.claimed").is_file(), "smoke supervisor failed or missing claim")
    need(smoke["runner"] == file_id(RUN / "runner.json") and smoke["inputs"] == file_id(RUN / "inputs.json"),
         "smoke source identities changed")
    cards = smoke["assignment"]
    need(len(set(cards.values())) == 2 and select_cards(smoke["pre_spawn_nvml"], smoke["scheduler_mask"],
         smoke["scheduler_device_order"]) == cards, "smoke scheduler GPU selection")
    require_idle(smoke["pre_spawn_nvml"], cards)
    both = []
    for sample in read_jsonl(RUN / "smoke-watchdog.jsonl"):
        need(not any(sample["conflicting"].values()), "GPU watchdog conflict")
        for arm, rows in sample["owned"].items():
            monitored = {(a["uuid"], a["pid"]) for a in sample["snapshot"]["apps"]}
            for row in rows:
                need((cards[arm], row["pid"]) in monitored and row["pgid"] == smoke["arms"][arm]["pgid"],
                     "watchdog ownership does not match the CUDA group on this UUID")
        need(sample["simultaneous"] == all(sample["owned"].values()), "simultaneous CUDA observation mismatch")
        if sample["simultaneous"]:
            both.append(sample["elapsed_seconds"])
    need(len(both) == smoke["simultaneous_cuda_samples"] >= 2 and
         0 < both[-1]-both[0] == smoke["simultaneous_cuda_sample_span_seconds"], "missing simultaneous CUDA samples")
    intervals = []
    for arm, uuid in cards.items():
        timing = smoke["arms"][arm]
        cap = smoke["budget_seconds"][arm]
        end = timing["elapsed_seconds"]
        begin = timing["spawn_offset_s"]
        exited = timing["exit_observed_offset_s"]
        need(timing["cleanup_verified"] and timing["remaining_owned_pids"] == timing["unattributed_pids"] == []
             and timing["returncode"] == 0 and cap <= SMOKE_CAP and 0 < begin <= exited <= end <= cap
             and timing["charged_seconds"] == smoke["charged_seconds"][arm] == math.ceil(end), f"{arm} smoke accounting")
        need(timing["cutoff_offset_s"] == cap-SHUTDOWN, f"{arm} cutoff offset")
        assert_production_cutoff(timing["argv"], arm, uuid)
        device = read_json(RUN / "smoke" / arm / "device.json")
        need(device["pgid"] == timing["pgid"], f"{arm} CUDA worker group")
        need(timing["training"] == check_training("smoke", arm, inputs, uuid), f"{arm} smoke summary changed")
        verify_probe(arm, task)
        intervals.append((begin, exited))
    need(0 < overlap(intervals) == smoke["process_overlap_seconds"], "smoke process wall overlap")
    need(sum(smoke["charged_seconds"].values()) <= 2*SMOKE_CAP, "smoke shared cap")
    forecast = estimate(ledger)
    need(forecast == read_json(RUN / "forecast.json"), "formal cap forecast receipt")
    need((RUN / "formal.claimed").exists() == ("formal" in ledger["attempts"]), "formal claim/ledger mismatch")
    if "formal" not in ledger["attempts"] and forecast["fits_cap"]:
        plan = allocation(ledger, "formal", {arm: a["projected_seconds"] for arm, a in forecast["arms"].items()})
        need(sum(plan.values()) + used == CAP, "formal allocation exceeds the shared cap")
    return {
        "smoke_gpu_seconds": smoke["charged_seconds"], "shared_remaining_gpu_seconds": ledger["remaining_gpu_seconds"],
        "simultaneous_cuda_samples": len(both), "formal_fits_cap": forecast["fits_cap"],
    }


def main():
    ap = argparse.ArgumentParser()
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--cpu-only", action="store_true", help="verify inputs and the CPU cutoff receipts")
    modes.add_argument("--inputs-only", action="store_true", help="audit data and config independently of the execution receipts")
    args = ap.parse_args()
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "acceptance requires an empty CUDA mask")
    grpo = trainer()
    import torch
    need(not torch.cuda.is_initialized(), "CPU acceptance used CUDA")
    inputs = validate_identities()
    need(Path(grpo.__file__) == CODE / "scripts/grpo.py", "acceptance imported wrong trainer")
    cfg = verify_configs(inputs, grpo)
    task, splits = task_and_splits(cfg)
    pids = verify_eval(inputs, task, splits)
    quota = verify_datasets(task, splits, pids, inputs)
    import_paths = imports_receipt()
    if args.inputs_only:
        need(not torch.cuda.is_initialized(), "CPU acceptance initialized CUDA")
        print({"status": "inputs_passed", "cuda_used_by_check": False, "length_quota": quota,
               "hypothetical_budget_checks": policy_checks(), "imports": import_paths})
        return
    need((RUN / "control-tests.json").is_file(), "CPU cutoff receipt missing, inspect control-attempt*.log")
    controls = read_json(RUN / "control-tests.json")
    need(all(controls[k] == v for k, v in policy_checks().items()) and controls["passed"] and not controls["cuda_used"]
         and all(controls[k] for k in ("atomic_ledger_restart_rejected", "durable_claim_rejected",
                                       "concurrent_lock_rejected", "cutoff_groups_gone", "interrupted_group_gone")),
         "missing or failed CPU budget/cutoff tests")
    verify_cpu_cutoff(controls)
    result = {"status": "passed", "cuda_used_by_check": False, "length_quota": quota, "dry_only": args.cpu_only}
    if not args.cpu_only:
        need(all(p.is_file() and p.stat().st_size > 0 for p in (HANDOFF, RUN / "REPRO.md", RUN / "USER_GUIDE_ZH.md",
                                                            RUN / "job.sh", RUN / "check-build.sh")),
             "missing launcher or handoff")
        result.update(verify_smokes(inputs, task))
    need(not torch.cuda.is_initialized(), "CPU acceptance initialized CUDA")
    print(result)


if __name__ == "__main__":
    main()
