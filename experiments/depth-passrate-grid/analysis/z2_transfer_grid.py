"""Figure Z2: the transfer grid. Each training arm against each test depth, colored by the change in accuracy.

    python experiments/depth-passrate-grid/analysis/z2_transfer_grid.py [--out figures/depth-passrate-grid]

What it reads (the run folders of rlvr.analysis.run_folders("all"): 30 grid runs, 8 A/C runs):
  - each run's eval_problems.jsonl: greedy correctness per test problem at step 0 and at the final step
    (summary.json "steps": 100 for the grid, 250 for A and C);
  - runs/tree-v1/eval_d34/<run name>/steps.parquet: D3 and D4 (3,000 problems each) of the final checkpoint, and
    runs/tree-v1/eval_d34/base/steps.parquet for their step-0 value (the base model; greedy, so the same for every
    seed). D3 and D4 were added after the first results were seen (post-hoc).

What it computes, per run and test depth: the change of greedy accuracy from step 0 to the final step on
  depth 2   E2 depth 2 (450 problems)
  depth 3   E2 depth 3 pooled with D3 (3,450), the measure P_d3 of d34_analysis.py (same numbers)
  depth 4   E2 depth 4 pooled with D4 (3,450), P_d4 of d34_analysis.py
  depth 5   E2 depth 5 pooled with D5 (1,950), the test "E2d5+D5" of rlvr.analysis.load_tests
Pooling counts every problem once (a mean over all problems, not a mean of the two sets' means).
Cell = the mean of that change over the arm's seeds (5 for the grid, 4 for A and C).

The rule for "better" (rlvr.analysis): each arm against its start, y = 0.0 (the change); judge() for the grid arms,
judge_late() for A and C (confirming seed: 3). se = sqrt(p (1 - p) / n), p = the arm's mean accuracy at the final
step, n = the pooled test size. Marks: "*" and bold text = verdict "result"; "(c)" = "candidate" (seeds 0-2 pass,
no confirmation possible; explained in the footnote only when some cell has it); no mark otherwise.

Figure choices: rows = the 8 arms in ARMS order, the final step in each label; columns = test depths 2-5. A diverging
blue/red map (blue = gain, red = loss; a pair safe for color-blind readers) with a gray midpoint at 0 and
symmetric limits, so a pale cell means a small change in either direction. The training depth = test depth cells
of the grid arms are outlined. A thin line separates the grid arms from A and C (other data, other step count).

Outputs in --out: z2_transfer_grid.csv (one row per arm and test depth: the per-seed changes, the mean drawn, final
accuracy, n, se, noise, verdict). plot_figures.py draws z2_transfer_grid.png and .pdf from it.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from rlvr.analysis import ARMS, EVAL, RUNS, arm_name, judge, judge_late, run_folders, summary
from rlvr.config import ROOT
from rlvr.io import read_jsonl

DEPTHS = (2, 3, 4, 5)
D34 = RUNS / "eval_d34"
NAME = "z2_transfer_grid"


def parquet_correct(folder: Path) -> dict[tuple[str, str], bool]:
    """(eval_set, pid) -> correct, for D3 and D4 of one eval_d34 folder."""
    df = pd.read_parquet(folder / "steps.parquet")
    return {(e, p): bool(c) for e, p, c in zip(df.eval_set, df.pid, df.correct)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "figures/depth-passrate-grid"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # The problems of each test depth: (eval_set, pid) pairs; D3/D4 come from the parquet files.
    e2 = read_jsonl(EVAL / "E2.jsonl")
    tests = {d: [("E2", r["pid"]) for r in e2 if r["depth"] == d] for d in DEPTHS}
    tests[5] += [("D5", r["pid"]) for r in read_jsonl(EVAL / "D5.jsonl")]
    base = parquet_correct(D34 / "base")
    for d in (3, 4):
        tests[d] += sorted(k for k in base if k[0] == f"D{d}")

    # arm -> seed -> depth -> (change, accuracy at the final step); arm -> final step
    val: dict[str, dict[int, dict[int, tuple[float, float]]]] = {}
    last_step: dict[str, int] = {}
    for f in run_folders("all"):
        s = summary(f)
        arm, seed, last = arm_name(s["dataset"]), s["seed"], s["steps"]
        last_step.setdefault(arm, last)
        assert last_step[arm] == last, (f.name, last)
        c = {(r["step"], r["eval_set"], r["pid"]): bool(r["correct"]) for r in read_jsonl(f / "eval_problems.jsonl")
             if r["step"] in (0, last) and r["eval_set"] in ("E2", "D5")}
        end = parquet_correct(D34 / f.name)
        res = {}
        for d in DEPTHS:
            start = [base[k] if k[0] in ("D3", "D4") else c[(0, *k)] for k in tests[d]]
            now = [end[k] if k[0] in ("D3", "D4") else c[(last, *k)] for k in tests[d]]
            res[d] = (float(np.mean(now) - np.mean(start)), float(np.mean(now)))
        assert seed not in val.get(arm, {}), (arm, seed)
        val.setdefault(arm, {})[seed] = res
    assert [a for a in ARMS if a in val] == list(ARMS), sorted(val)
    n = {d: len(tests[d]) for d in DEPTHS}
    assert n == {2: 450, 3: 3450, 4: 3450, 5: 1950}, n

    rows, mean = [], np.zeros((len(ARMS), len(DEPTHS)))
    for i, a in enumerate(ARMS):
        rule = judge_late if a in ("A", "C") else judge
        for j, d in enumerate(DEPTHS):
            x = {s: v[d][0] for s, v in val[a].items()}
            p = float(np.mean([v[d][1] for v in val[a].values()]))
            se = float(np.sqrt(p * (1 - p) / n[d]))
            r = rule(x, 0.0, se)
            mean[i, j] = np.mean(list(x.values()))
            verdict = r["verdict"]
            rows.append([a, last_step[a], d, n[d], ";".join(f"{s}:{x[s]:.6g}" for s in sorted(x)),
                         f"{mean[i, j]:.6g}", f"{p:.4f}", f"{se:.6g}", f"{r['noise']:.6g}", r["all_seeds"], verdict])
    with (out / f"{NAME}.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "final_step", "test_depth", "n_problems", "change_by_seed", "mean_change",
                    "acc_end_mean", "se", "noise", "all_seeds", "verdict"])
        w.writerows(rows)

    print(f"wrote {out}/{NAME}.csv")


if __name__ == "__main__":
    main()
