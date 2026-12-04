"""Make D5, a new depth-5 test set for the grid of depth and pass rate (M3, one depth up for depth-4 arms).

    python scripts/make_depth5_set.py --out <new, empty folder> [--depth 5] [--per-group 500]

--depth and --per-group (added 2026-12-03) make the same kind of set at another depth: D<depth>.jsonl, seed
5000 + depth. The defaults make D5 as before (seed 5005). D3 and D4 (1,000 per group) were added after the grid
and A-against-C runs, to narrow the sampling error at depths 3 and 4.

Writes, under --out:

  D5.jsonl        PER_GROUP depth-5 problems for each group H, L and mixed, from the task's `eval` pool and free
                  of held-out edges (not novel), input lengths cycling through task.str_lens, drawn with
                  rlvr.sets.stratified_set as scripts/make_eval_sets.py draws E2 (task and splits of the base
                  checkpoint's run_config.yaml, seed SEED). Rows as in <data>/eval/<version>/E2.jsonl, with
                  eval_set = D5. Belongs in that eval folder, where scripts/grpo.py reads it (rl.eval_sets).
  D5.meta.json    seed, counts by group and input length, and the files whose problems were excluded

Excluded (and checked afterwards): every problem in a *.jsonl of the eval folder and in the candidate files
of the grid's training sets (POOLS). The script fails with an AssertionError if a check fails.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rlvr.config import load_config, resolve, task_and_splits  # noqa: E402
from rlvr.io import problems_to_rows, read_jsonl, write_jsonl  # noqa: E402
from rlvr.sets import stratified_set  # noqa: E402

MODEL_ID = "pt-tree-mix-cf0.0035-s0"
BASE_CONFIG = f"checkpoints/tree-v1/{MODEL_ID}/run_config.yaml"
POOLS = [f"runs/tree-v1/{MODEL_ID}/calib/pilot_candidates.jsonl",
         f"runs/tree-v1-ext/{MODEL_ID}/calib/pilot_candidates.jsonl"]
GROUPS = ["H", "L", "mixed"]
PER_GROUP = 500
SEED = 5005


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder; must not exist or be empty")
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--per-group", type=int, default=PER_GROUP)
    args = ap.parse_args()
    out, depth, per_group = Path(args.out), args.depth, args.per_group
    name, seed = f"D{depth}", 5000 + depth
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")

    cfg = load_config(BASE_CONFIG)
    task, splits = task_and_splits(cfg)
    eval_dir = Path(cfg["paths"]["data"]) / "eval" / cfg["eval"]["version"]
    excluded = [str(eval_dir / f.name) for f in sorted(resolve(eval_dir).glob("*.jsonl"))] + POOLS
    pids = {f: {r["pid"] for r in read_jsonl(resolve(f))} for f in excluded}
    exclude = set().union(*pids.values())

    probs = stratified_set(splits, "eval", [depth], GROUPS, per_group, random.Random(seed), set(exclude))
    rows = problems_to_rows(task, probs, eval_set=name)

    new = [r["pid"] for r in rows]
    assert len(set(new)) == len(new) == per_group * len(GROUPS), f"{name} has a pid twice or the wrong size"
    assert not set(new) & exclude, f"{name} shares a pid with an excluded file"
    assert all(p.depth == depth and splits.pool_of(p.pid) == "eval" and not splits.has_heldout(p) for p in probs)
    assert Counter(p.group for p in probs) == {g: per_group for g in GROUPS}

    write_jsonl(out / f"{name}.jsonl", rows)
    by = Counter((r["group"], r["str_len"]) for r in rows)
    meta = {"base_config": BASE_CONFIG, "seed": seed, "pool": "eval", "novel": False, "depth": depth,
            "n": len(rows), "by_group": dict(Counter(p.group for p in probs)),
            "by_group_and_str_len": {g: {L: by[(g, L)] for L in task.str_lens} for g in GROUPS},
            "excluded_files": {f: len(s) for f, s in pids.items()}}
    (out / f"{name}.meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
