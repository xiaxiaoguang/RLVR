"""Figure Z5: the step score (partial credit) at depth 5, where accuracy starts near .02, so its changes are small.

    python experiments/depth-passrate-grid/analysis/z5_step_score.py [--out figures/depth-passrate-grid]

The step score of one problem (rlvr/steps.py, first_error) is the number of leading correct step lines of the
greedy completion: a line counts only if its operator, its arguments and its result all equal the expected line, and
counting stops at the first wrong or missing line. It runs from 0 to n_ops (the problem's number of operations).
eval.jsonl holds only its means per test group (column step_score; step_frac = the same divided by n_ops), but each
run's eval_problems.jsonl holds it per problem (field n_correct), so this script works per problem. (The D3/D4
parquet files also hold n_correct; they are not used here, as the brief asks for E2 at depths 2-4.)

What it reads: each run of rlvr.analysis.run_folders("all") (30 grid runs, 8 A/C runs), its eval_problems.jsonl at
step 0 and at the final step (summary.json "steps": 100 for the grid, 250 for A and C).

What it computes, per run and test: the change of the mean step score from step 0 to the final step, on
  E2d5+D5  E2 depth 5 (450) and D5 (1,500) pooled: the mean over all 1,950 problems (= the n-weighted mean of the
           two sets' means); the measure drawn
  E2d5, D5 each alone (CSV only)
  E2d2, E2d3, E2d4   E2 at depths 2, 3, 4 (450 each; CSV only, for comparison)
Raw counts, not step_frac: every run sees the same problems, so a change in the count compares fairly across arms.

The rule for "better" (rlvr.analysis): each arm against its start, y = 0.0 (the change); judge() for the grid arms,
judge_late() for A and C. se = sd / sqrt(n): sd = the standard deviation (ddof 1) of the per-problem step scores at
the final step, taken in each run and combined over the arm's seeds as the root mean square; n = the test size. This
treats the start as fixed (step 0 is the same greedy base model for every seed, checked below), as the accuracy se
of grid_analysis.py does.

Figure choice: a dot plot, one row per arm (ARMS order, final step in the label), one dot per seed and a black tick
for the mean, x = the change in step score on the pooled depth-5 test, with a line at 0. It shows the seed spread
next to the mean, which is what the rule judges (noise against the change), and keeps the one claim (does depth-5
partial credit move?) in one panel. A heatmap in the Z2 layout would put step scores of different scales side by
side (depth 2 runs to 2-3 steps, depth 5 to 5 or more) and hide the seeds; depths 2-4 stay in the CSV.

Outputs in --out: z5_step_score.csv (one row per arm and test: start, per-seed changes, mean, end mean, sd, se, noise,
verdict; the rows of test E2d5+D5 are the numbers drawn). plot_figures.py draws z5_step_score.png and .pdf from it.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from rlvr.analysis import ARMS, EVAL, arm_name, judge, judge_late, run_folders, summary
from rlvr.config import ROOT
from rlvr.io import read_jsonl

NAME = "z5_step_score"
DRAWN = "E2d5+D5"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "figures/depth-passrate-grid"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    e2 = read_jsonl(EVAL / "E2.jsonl")
    tests = {f"E2d{d}": [("E2", r["pid"]) for r in e2 if r["depth"] == d] for d in (2, 3, 4, 5)}
    tests["D5"] = [("D5", r["pid"]) for r in read_jsonl(EVAL / "D5.jsonl")]
    tests[DRAWN] = tests["E2d5"] + tests["D5"]
    order = [DRAWN, "E2d5", "D5", "E2d2", "E2d3", "E2d4"]

    # arm -> seed -> test -> (change, mean at the final step, variance at the final step); test -> start value
    val: dict[str, dict[int, dict[str, tuple[float, float, float]]]] = {}
    start: dict[str, float] = {}
    last_step: dict[str, int] = {}
    for f in run_folders("all"):
        s = summary(f)
        arm, seed, last = arm_name(s["dataset"]), s["seed"], s["steps"]
        last_step.setdefault(arm, last)
        assert last_step[arm] == last, (f.name, last)
        sc = {(r["step"], r["eval_set"], r["pid"]): r["n_correct"] for r in read_jsonl(f / "eval_problems.jsonl")
              if r["step"] in (0, last) and r["eval_set"] in ("E2", "D5")}
        res = {}
        for t in order:
            s0 = np.array([sc[(0, *k)] for k in tests[t]], float)
            s1 = np.array([sc[(last, *k)] for k in tests[t]], float)
            start.setdefault(t, float(s0.mean()))
            assert abs(start[t] - s0.mean()) < 1e-12, (f.name, t)  # step 0 is the same for every run
            res[t] = (float(s1.mean() - s0.mean()), float(s1.mean()), float(s1.var(ddof=1)))
        assert seed not in val.get(arm, {}), (arm, seed)
        val.setdefault(arm, {})[seed] = res
    assert [a for a in ARMS if a in val] == list(ARMS), sorted(val)

    rows = []
    for a in ARMS:
        rule = judge_late if a in ("A", "C") else judge
        for t in order:
            x = {s: v[t][0] for s, v in val[a].items()}
            sd = float(np.sqrt(np.mean([v[t][2] for v in val[a].values()])))
            se = sd / np.sqrt(len(tests[t]))
            r = rule(x, 0.0, se)
            m = float(np.mean(list(x.values())))
            rows.append([a, last_step[a], t, len(tests[t]), f"{start[t]:.6g}",
                         ";".join(f"{s}:{x[s]:.6g}" for s in sorted(x)), f"{m:.6g}",
                         f"{np.mean([v[t][1] for v in val[a].values()]):.6g}", f"{sd:.6g}", f"{se:.6g}",
                         f"{r['noise']:.6g}", r["all_seeds"], r["verdict"]])
    with (out / f"{NAME}.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "final_step", "test", "n_problems", "start_step_score", "change_by_seed", "mean_change",
                    "end_mean", "sd_end", "se", "noise", "all_seeds", "verdict"])
        w.writerows(rows)

    print(f"wrote {out}/{NAME}.csv")


if __name__ == "__main__":
    main()
