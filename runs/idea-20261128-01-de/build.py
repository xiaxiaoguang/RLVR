"""Construct the matched pilot datasets and freeze their training inputs."""
import argparse
from collections import Counter
from copy import deepcopy
from itertools import islice
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import yaml

from common import (
    ARMS, B, BASE, CODE, EVAL_COUNTS, EVAL_ROOT, ENV, EXT, FORMAL_STEPS, HEAD, LABELS,
    MODEL, OLD, PINNED, PRIOR, REFERENCE_CONFIG, REFERENCE_SUMMARY, ROOT, RUN, SMOKE_STEPS,
    TASK_CONFIG, TREE, config_path, dataset_path, file_id, git, imports_receipt, need,
    order_path, python_source, read_json, read_jsonl, spec_path, trainer, write_json, write_jsonl,
)
from rlvr.config import load_config, load_yaml, task_and_splits
from rlvr.tokenizer import CharTokenizer
from scripts.build_dataset import cell_mask, draw, summarize, validate_spec

IDENTITY = (
    "pid", "task_fingerprint", "depth", "group", "str_len", "funcs", "origin",
    "n_ops", "n_binary", "n_ternary", "shape_id", "max_live_values",
)
ANNOTATIONS = ("skippable", "p_hat", "p_hat_relabel", "k_relabel", "n_correct_relabel")


def join_candidates(args, task, splits):
    rows = []
    pool_pids = set()
    for path, count in ((args.old_candidates, 40_000), (args.extension_candidates, 5_000)):
        previous = len(rows)
        for row in read_jsonl(path):
            pid = row["pid"]
            need(pid not in pool_pids and row["origin"] == "pilot", f"repeated/non-pilot PID: {path} {pid}")
            p = task.from_dict(row)
            need(splits.pool_of(pid) == "rl" and not splits.has_heldout(p), f"RL split mismatch: {path} {pid}")
            pool_pids.add(pid)
            rows.append(row)
        need(len(rows) - previous == count, f"candidate count: {path}")
    labels = pd.read_parquet(args.labels_dir / f"{MODEL}.parquet").to_dict("records")
    by_pid = {label["pid"]: label for label in labels}
    need(len(by_pid) == len(labels) and set(by_pid) == pool_pids, "candidate/label PID sets differ")
    for row in rows:
        label = by_pid[row["pid"]]
        need(label["model_id"] == MODEL and type(label["skippable"]) is bool, f"label model/type: {row['pid']}")
        label["funcs"] = label["funcs"].tolist()
        for field in IDENTITY:
            need(row[field] == label[field], f"candidate/label mismatch: {row['pid']} {field}")
        row.update({key: label[key] for key in ANNOTATIONS}, label_source=label["source"])
    return pd.DataFrame(rows)


def quotas(counts, target):
    total = sum(counts.values())
    need(total >= target, f"E stratum supply {total} < {target}")
    parts = {n: divmod(target * v, total) for n, v in counts.items()}
    result = {n: q for n, (q, _) in parts.items()}
    for n in sorted(parts, key=lambda n: (-parts[n][1], n))[:target - sum(result.values())]:
        result[n] += 1
    return result


def stats(values):
    vals = np.asarray(values, dtype=float)
    return dict(zip(
        ("min", "p05", "median", "p95", "max", "mean", "std_population"),
        [*map(float, np.quantile(vals, [0, .05, .5, .95, 1])), float(vals.mean()), float(vals.std())],
    ))


def sampler_order(pids, seed):
    rng = np.random.default_rng(seed)
    total = FORMAL_STEPS * B
    order = np.concatenate([rng.permutation(len(pids)) for _ in range(-(-total // len(pids)))])
    for step in range(FORMAL_STEPS):
        yield {"step": step + 1, "pids": [pids[i] for i in order[step*B:(step+1)*B]]}


def eval_inputs(task, splits):
    formal = EVAL_ROOT / "eval/v1"
    prior = read_json(PRIOR / "inputs.json")
    actual = {}
    all_eval = set()
    for name, count in EVAL_COUNTS.items():
        path = formal / f"{name}.jsonl"
        ident = file_id(path)
        ref = prior["eval"][name]
        need(ident == {k: ref[k] for k in ident} and ref["n"] == count, f"frozen eval mismatch: {path}")
        pids = set()
        for row in read_jsonl(path):
            p = task.from_dict(row)
            need(splits.pool_of(p.pid) == "eval" and splits.has_heldout(p) == (name == "E4"), f"eval split: {p.pid}")
            need(p.pid not in pids and p.pid not in all_eval, f"repeated frozen eval PID: {p.pid}")
            pids.add(p.pid)
        need(len(pids) == count, f"eval PID count: {path}")
        all_eval.update(pids)
        actual[name] = {"path": str(path), "n": count, **ident}
    return actual, all_eval


def configs_for(arm, output, grpo):
    reference = load_yaml(REFERENCE_CONFIG)
    formal = deepcopy(reference)
    formal["data"]["dataset"] = str(dataset_path(arm, output))
    formal["paths"]["runs"] = str(output / "formal" / arm)
    formal["rl"]["tag"] = f"de-{arm.lower()}"
    smoke = deepcopy(formal)
    smoke["paths"].update(data=str(output / "tiny-data"), runs=str(output / "smoke" / arm))
    smoke["rl"].update(tag=f"de-{arm.lower()}-smoke", steps=SMOKE_STEPS, eval_sets=[])
    paths = []
    for mode, config in (("formal", formal), ("smoke", smoke)):
        raw = config_path(mode, arm, output)
        resolved = config_path(mode, arm, output, resolved=True)
        with raw.open("x") as f:
            yaml.safe_dump(config, f, sort_keys=False)
        with resolved.open("x") as f:
            yaml.safe_dump(grpo.rl_config(str(raw), []), f, sort_keys=False)
        paths.extend((raw, resolved))
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-config", type=Path, required=True)
    ap.add_argument("--old-candidates", type=Path, required=True)
    ap.add_argument("--extension-candidates", type=Path, required=True)
    ap.add_argument("--labels-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=RUN)
    args = ap.parse_args()
    output = Path(os.path.abspath(args.output))
    started = time.monotonic()
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "builder requires an empty CUDA mask")
    need(args.task_config.absolute() == TASK_CONFIG, "pass the explicit isolated tree-v1 task config")
    need(args.old_candidates.absolute() == OLD and args.extension_candidates.absolute() == EXT
         and args.labels_dir.absolute() == LABELS, "pass the original two candidate sources and merged labels")
    need(not (output / "inputs.json").exists(), f"build output already exists: {output}")
    need(git("rev-parse", "HEAD") == HEAD and git("rev-parse", "HEAD^{tree}") == TREE, "worktree identity")
    for path, digest in PINNED.items():
        need(file_id(path)["sha256"] == digest, f"pinned SHA256 mismatch: {path}")
    grpo = trainer()
    checkpoint = load_yaml(BASE / "run_config.yaml")
    cfg = load_config(args.task_config.absolute())
    ref_config = grpo.rl_config(str(REFERENCE_CONFIG), [])
    for key in ("task", "splits", "model"):
        need(cfg[key] == checkpoint[key] == ref_config[key], f"tree task recipe mismatch: {key}")
    task, splits = task_and_splits(cfg)
    tok = CharTokenizer.load(BASE / "tokenizer.json")
    need(tok.vocab == task.tokenizer().vocab, "checkpoint tokenizer mismatch")
    eval_manifest, eval_pids = eval_inputs(task, splits)
    eval_files = sorted((EVAL_ROOT / "eval/v1").glob("*.jsonl"))
    all_eval = eval_pids | {r["pid"] for r in read_jsonl(EVAL_ROOT / "eval/v1/calib.jsonl")}

    pool = join_candidates(args, task, splits)
    need(not set(pool.pid) & all_eval, "candidate/evaluation overlap")
    specs, selected, supplies, exclusions = {}, {}, {}, {}
    for arm, (name, depth, group) in ARMS.items():
        spec = load_yaml(spec_path(arm))
        validate_spec(spec)
        need(spec == {"name": name, "model_id": MODEL, "n": 500, "seed": 0, "pool_origin": ["pilot"],
                      "p_label": "relabel", "cells": [{"depth": depth, "group": group, "frac": 1.0,
                                                      "p_range": [0.4, 0.6]}],
                      "match_covariates": ["str_len"], "sampler": "static"}, f"unexpected {arm} spec")
        specs[arm] = spec
        cell = spec["cells"][0]
        candidates = pool[cell_mask(pool, {k: cell[k] for k in ("depth", "group")})]
        kept = candidates[~candidates.skippable]
        hit = kept[cell_mask(kept, cell, "p_hat_relabel")].sort_values("pid")
        counts = Counter(map(int, hit.str_len))
        selected[arm] = hit
        supplies[arm] = dict(sorted(counts.items()))
        removed = len(candidates) - len(hit)
        exclusions[arm] = {
            "candidates": len(candidates), "skippable": len(candidates) - len(kept),
            "skippable_share": (len(candidates) - len(kept)) / len(candidates),
            "missing_relabel_among_non_skippable": int(kept.p_hat_relabel.isna().sum()),
            "outside_range_among_non_skippable": int(kept.p_hat_relabel.notna().sum()) - len(hit),
            "excluded_total": removed, "excluded_share": removed / len(candidates),
            "eligible": len(hit), "eligible_by_length": supplies[arm],
        }
    need(len(selected["E"]) <= len(selected["D"]), "specified reference arm E is no longer the smaller cell")
    length_counts = quotas(supplies["E"], specs["E"]["n"])
    need(all(supplies["D"].get(n, 0) >= k for n, k in length_counts.items()), "D cannot fill E length quotas")

    for folder in ("datasets", "order", "configs", "tiny-data/eval/v1"):
        (output / folder).mkdir(exist_ok=True, parents=True)
    tiny = output / "tiny-data/eval/v1/probe.jsonl"
    with (EVAL_ROOT / "eval/v1/probe.jsonl").open("rb") as src, tiny.open("xb") as dst:
        dst.writelines(islice(src, 2))
    paths = list(PINNED) + python_source() + eval_files + [TASK_CONFIG, OLD, EXT, REFERENCE_CONFIG,
            REFERENCE_SUMMARY, PRIOR / "inputs.json", BASE / "config.json", BASE / "run_config.yaml",
            BASE / "generation_config.json", BASE / "tokenizer.json", ENV / "pyproject.toml",
            ENV / ".python-version", tiny]
    summary = {"dataset_seed": 0, "rl_seed": ref_config["seed"], "task_fingerprint": task.fingerprint,
               "length_reference": "E", "length_quotas": length_counts, "arms": {}}
    for arm in ARMS:
        rng = np.random.default_rng(specs[arm]["seed"])
        parts = [draw(selected[arm][selected[arm].str_len == n], k, rng, None) for n, k in length_counts.items()]
        sample = pd.concat(parts)
        sample = sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)
        covariates = ["n_ops", "n_binary", "n_ternary", "max_live_values"]
        prompts = [len(tok.encode(p, add_bos=True)) for p in sample.prompt]
        data = dataset_path(arm, output)
        order = order_path(arm, output)
        write_jsonl(data, sample.to_dict("records"))
        write_jsonl(order, sampler_order(sample.pid.tolist(), ref_config["seed"]))
        summary["arms"][arm] = {
            "dataset": str(data), "dataset_id": file_id(data), "spec": specs[arm],
            "exclusions": exclusions[arm], "composition": summarize(sample),
            "p_hat_relabel": stats(sample.p_hat_relabel),
            "relabel_frequencies": dict(sorted(Counter(map(str, sample.p_hat_relabel)).items())),
            "covariates": {**{k: stats(sample[k]) for k in covariates}, "prompt_tokens_with_bos": stats(prompts)},
        }
        paths.extend((data, order, spec_path(arm), *configs_for(arm, output, grpo)))
    schedule = {"formal": {name: list(range(0, FORMAL_STEPS + 1, 25 if name == "probe" else 50))
                           for name in EVAL_COUNTS},
                "smoke": {"probe": [0, SMOKE_STEPS]}}
    write_json(output / "data-summary.json", summary)
    write_json(output / "inputs.json", {
        "head": HEAD, "tree": TREE, "main_checkout_head": git("rev-parse", "HEAD", root=ROOT),
        "task_fingerprint": task.fingerprint, "files": {str(p): file_id(p) for p in sorted(set(paths))},
        "eval": eval_manifest, "schedules": schedule, "build_imports": imports_receipt(),
        "wall_seconds": time.monotonic() - started,
    })
    print(yaml.safe_dump({"candidate_join": len(pool), "eval_counts": EVAL_COUNTS,
                          "length_quotas": length_counts, "exclusions": exclusions}, sort_keys=False))


if __name__ == "__main__":
    main()
