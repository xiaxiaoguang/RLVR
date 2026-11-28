"""Check a group of matched RL datasets before training, and report their covariates.

    python scripts/check_matched_sets.py data/tree-v1/datasets/pt-tree-mix-cf0.0035-s0/de_d2L_500.jsonl \\
        data/tree-v1/datasets/pt-tree-mix-cf0.0035-s0/de_d2H_500.jsonl \\
        data/tree-v1/datasets/pt-tree-mix-cf0.0035-s0/de_d4H_500.jsonl \\
        --labels data/tree-v1-merged/labels/pt-tree-mix-cf0.0035-s0.parquet --eval-dir data/tree-v1/eval/v1 \\
        --config checkpoints/tree-v1/pt-tree-mix-cf0.0035-s0/run_config.yaml [--p-range 0.4 0.6] [--out report.json]

Checks (exit code 1 if any fails): every set has the same number of problems and the same counts per input
length; no pid twice in a set, in two sets, or in any *.jsonl of the eval dir; every problem is in the labels
file, is not skippable and has p_hat_relabel in --p-range (inclusive), according to the labels (joined by pid).

Report per set (printed as a Markdown table; --out writes it with the checks as JSON): n, counts by depth,
group, input length and label `source` (if the labels have it), mean and sample std (ddof 1) of p_hat and
p_hat_relabel from the labels, means of n_ops, n_binary, n_ternary and max_live_values, mean token length of
the prompt (no <bos>) and of the reference completion (task.format_target, with <eos>), and the number of
unique function combinations (rlvr.io.combination_keys). --config gives the task (and so the tokenizer);
the rows are checked against it with task.from_dict.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from rlvr.config import load_config, task_and_splits  # noqa: E402
from rlvr.difficulty import in_p_range  # noqa: E402
from rlvr.io import combination_keys, read_jsonl  # noqa: E402

LABEL_NEEDS = ["pid", "skippable", "p_hat", "p_hat_relabel"]
STRUCTURE = ["n_ops", "n_binary", "n_ternary", "max_live_values"]


def _counts(s: pd.Series) -> dict:
    return {(int(k) if not isinstance(k, str) else k): int(v) for k, v in s.value_counts().sort_index().items()}


def set_report(rows: pd.DataFrame, labels: pd.DataFrame, task) -> dict:
    missing = [c for c in ["pid", "depth", "group", "str_len", *STRUCTURE] if c not in rows]
    if missing:
        raise SystemExit(f"set rows have no {missing}")
    lab = labels.set_index("pid").reindex(rows.pid)
    tok = task.tokenizer()
    problems = [task.from_dict(r) for r in rows.to_dict("records")]
    r = {"n": len(rows), "by_depth": _counts(rows.depth), "by_group": _counts(rows.group),
         "by_str_len": _counts(rows.str_len)}
    if "source" in labels:
        r["by_source"] = _counts(lab.source.dropna())
    for c in ("p_hat", "p_hat_relabel"):
        r[f"mean_{c}"], r[f"std_{c}"] = float(lab[c].mean()), float(lab[c].std(ddof=1))
    r.update({f"mean_{c}": float(rows[c].mean()) for c in STRUCTURE})
    r["mean_prompt_tokens"] = float(sum(len(tok.encode(task.format_prompt(p))) for p in problems) / len(problems))
    r["mean_target_tokens"] = float(sum(len(tok.encode(task.format_target(p))) for p in problems) / len(problems))
    r["unique_combos"] = int(combination_keys(rows).nunique())
    return r


def check(sets: dict[str, pd.DataFrame], labels: pd.DataFrame, eval_pids: set, p_range, task) -> dict:
    """{p_range, sets: {name: report}, checks: [{check, pass, detail}], pass}."""
    missing = [c for c in LABEL_NEEDS if c not in labels]
    if missing:
        raise SystemExit(f"labels have no {missing}")
    if labels.pid.duplicated().any():
        raise SystemExit("labels have a pid twice")
    reports = {name: set_report(rows, labels, task) for name, rows in sets.items()}
    checks = []

    def add(name: str, bad: dict):
        checks.append({"check": name, "pass": not bad, "detail": bad})

    ns = {k: r["n"] for k, r in reports.items()}
    add("same n", ns if len(set(ns.values())) > 1 else {})
    lens = {k: r["by_str_len"] for k, r in reports.items()}
    add("same length counts", lens if any(v != next(iter(lens.values())) for v in lens.values()) else {})
    add("no pid twice in a set", {k: int(rows.pid.duplicated().sum()) for k, rows in sets.items()
                                  if rows.pid.duplicated().any()})
    names = list(sets)
    add("no pid in two sets", {f"{a} & {b}": len(set(sets[a].pid) & set(sets[b].pid))
                               for i, a in enumerate(names) for b in names[i + 1:]
                               if set(sets[a].pid) & set(sets[b].pid)})
    add("no pid in the eval sets", {k: len(set(rows.pid) & eval_pids) for k, rows in sets.items()
                                    if set(rows.pid) & eval_pids})
    known = set(labels.pid)
    add("every pid in the labels", {k: int((~rows.pid.isin(known)).sum()) for k, rows in sets.items()
                                    if not rows.pid.isin(known).all()})
    lab = labels.set_index("pid")
    skip, out = {}, {}
    for k, rows in sets.items():
        sel = lab.reindex(rows.pid[rows.pid.isin(known)])
        n_skip = int(sel.skippable.astype(bool).sum())
        n_out = int((~in_p_range(sel.p_hat_relabel, list(p_range))).sum())
        if n_skip:
            skip[k] = n_skip
        if n_out:
            out[k] = n_out
    add("none skippable", skip)
    add(f"p_hat_relabel in [{p_range[0]}, {p_range[1]}]", out)
    return {"p_range": list(p_range), "sets": reports, "checks": checks, "pass": all(c["pass"] for c in checks)}


def markdown(rep: dict) -> str:
    def fmt(v):
        if isinstance(v, dict):
            return " ".join(f"{k}:{n}" for k, n in v.items())
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    names = list(rep["sets"])
    keys = list(next(iter(rep["sets"].values())))
    md = ["| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    md += [f"| {k} | " + " | ".join(fmt(rep["sets"][n].get(k, "")) for n in names) + " |" for k in keys]
    md += ["", "| check | result | detail |", "|---|---|---|"]
    md += [f"| {c['check']} | {'pass' if c['pass'] else 'FAIL'} | {json.dumps(c['detail']) if c['detail'] else ''} |"
           for c in rep["checks"]]
    return "\n".join(md)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="+", help="dataset .jsonl files")
    ap.add_argument("--labels", required=True, help="labels parquet (pid, skippable, p_hat, p_hat_relabel[, source])")
    ap.add_argument("--eval-dir", required=True, help="no pid of the sets may be in any *.jsonl here")
    ap.add_argument("--config", required=True, help="config with the task, e.g. the base checkpoint's run_config.yaml")
    ap.add_argument("--p-range", nargs=2, type=float, default=[0.4, 0.6])
    ap.add_argument("--out", default=None, help="write the report as JSON")
    args = ap.parse_args(argv)
    sets = {Path(p).stem: pd.DataFrame(read_jsonl(p)) for p in args.sets}
    if len(sets) != len(args.sets):
        raise SystemExit("two sets have the same file name")
    eval_files = sorted(Path(args.eval_dir).glob("*.jsonl"))
    if not eval_files:
        raise SystemExit(f"no *.jsonl in {args.eval_dir}")
    eval_pids = {r["pid"] for f in eval_files for r in read_jsonl(f)}
    task, _ = task_and_splits(load_config(args.config))
    rep = check(sets, pd.read_parquet(args.labels), eval_pids, args.p_range, task)
    rep["inputs"] = {"sets": args.sets, "labels": args.labels, "eval_dir": args.eval_dir,
                     "eval_files": [f.name for f in eval_files], "config": args.config}
    print(markdown(rep))
    print("\nall checks pass" if rep["pass"] else "\nFAILED")
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=1) + "\n")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
