"""Signal groups of a run, counted again from its rollouts.jsonl (G6 and G2 of README.md beside analysis/).

    .venv/bin/python experiments/depth-followup/analysis/followup_signals.py <run folder> [<run folder> ...] [--check]

For each (step, problem) row of rollouts.jsonl (G = 8 answers):
  logged   the group's logged rewards are not all equal (what scripts/grpo.py counts as signal_frac; for a run with
           rl.reward=partial these are partial rewards, so almost every group counts: Sig_part)
  binary   the group has both right and wrong final answers, judged again from the logged completions with the
           binary reward of rlvr/rewards.py (task.parse_answer(completion) == problem answer): Sig_bin
The problems come from the run's dataset file (run_config.yaml data.dataset), the task from its run_config.yaml.
Prints, per run and in total over steps 1..S (S = 50 and the last step): the two counts, and both counts per
training depth. --check also requires, for a run with the binary reward, that the binary count equals the logged
count and the grid's count (round(signal_frac x prompts_per_step) summed over steps, from metrics.jsonl); it fails
with an AssertionError otherwise. This checks that the count again from completions is right.
signals(folder) returns the counts for followup_analysis.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import yaml  # noqa: E402

from rlvr.config import resolve  # noqa: E402
from rlvr.io import read_jsonl  # noqa: E402
from rlvr.task import make_task  # noqa: E402


def signals(folder: Path, steps: tuple[int, ...] | None = None) -> dict:
    """{S: {"logged": n, "binary": n, "logged_d<K>": n, "binary_d<K>": n}} for S in steps (default 50 and last)."""
    cfg = yaml.safe_load((folder / "run_config.yaml").read_text())
    task = make_task(cfg["task"])
    problems = {r["pid"]: task.from_dict(r) for r in read_jsonl(resolve(cfg["data"]["dataset"]))}
    last = cfg["rl"]["steps"]
    steps = steps or (50, last)
    per_step: dict[int, Counter] = {}
    for r in read_jsonl(folder / "rollouts.jsonl"):
        if "completions" not in r:
            raise SystemExit(f"{folder}: rollouts.jsonl has no completions (rl.log_completions was off)")
        p = problems[r["pid"]]
        right = [task.parse_answer(t) == p.answer for t in r["completions"]]
        c = per_step.setdefault(r["step"], Counter())
        lg = max(r["rewards"]) > min(r["rewards"])
        bn = any(right) and not all(right)
        c["logged"] += lg
        c["binary"] += bn
        c[f"logged_d{r['depth']}"] += lg
        c[f"binary_d{r['depth']}"] += bn
    return {S: dict(sum((per_step[s] for s in per_step if s <= S), Counter())) for S in steps}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--check", action="store_true", help="binary runs: recount == logged == metrics.jsonl count")
    a = ap.parse_args()
    for f in map(Path, a.runs):
        cfg = yaml.safe_load((f / "run_config.yaml").read_text())
        reward = cfg["rl"]["reward"]
        out = signals(f)
        for S, c in out.items():
            print(f"{f.name} reward={reward} steps 1-{S}: " + " ".join(f"{k}={v}" for k, v in sorted(c.items())))
        if a.check and reward == "binary":
            m = read_jsonl(f / "metrics.jsonl")
            B = cfg["rl"]["prompts_per_step"]
            for S, c in out.items():
                grid = sum(round(x["signal_frac"] * B) for x in m if x["step"] <= S)
                assert c["binary"] == c["logged"] == grid, f"{f.name} S={S}: {c['binary']} {c['logged']} {grid}"
            print(f"{f.name}: check passed (binary count = logged count = metrics.jsonl count)")


if __name__ == "__main__":
    main()
