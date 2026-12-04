"""Judge the sampler comparison: A (static sampler) against C (learnability sampler) on the pool.

    python experiments/sampler-ac/analysis/ac_analysis.py --out <new folder> [run folders ...]

Without run folders it reads runs/tree-v1/rl-pt-tree-mix-cf0.0035-s0-ac_{A,C}_pool-G8-s<seed> (no tag).
Tests and the rule for "better" come from rlvr/analysis.py (load_tests, judge_late). judge_late differs from judge in one way: the
confirming seeds are the seeds above 2 that both arms have (A and C have seeds 0 to 3, so seed 3 alone), also for
one arm against its start.

Measures, each from step 0 to step S (S = 50, 100, 150, 200, 250; the plan's step is 250):
  G_dK   the change of greedy accuracy on E2 at depth K (K = 2, 3, 4, 5; 450 problems each). The pool has
         depths 2 and 4 only.
  S_dK   G_dK / the number of groups with a signal in steps 1..S (signal_frac x prompts_per_step)
  N      the number of groups with a signal in steps 1..S (P6: C has more than A); its se is taken as 0
Paired counts: for each E2 problem of a depth, the share of seeds of each arm that solved it at step S.
Outputs in --out: report.md, measures.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from rlvr.analysis import MODEL, ROOT, judge_late, load_tests
from rlvr.io import read_jsonl

STEPS = (50, 100, 150, 200, 250)
DEPTHS = (2, 3, 4, 5)


class Run:
    def __init__(self, folder: Path, tests: dict):
        s = json.loads((folder / "summary.json").read_text())
        self.arm, self.seed, self.folder = s["dataset"].removeprefix("ac_").removesuffix("_pool"), s["seed"], folder
        self.correct = {(r["step"], r["eval_set"], r["pid"]): bool(r["correct"])
                        for r in read_jsonl(folder / "eval_problems.jsonl")}
        m = read_jsonl(folder / "metrics.jsonl")
        self.signals = {S: sum(round(x["signal_frac"] * s["prompts_per_step"]) for x in m if x["step"] <= S)
                        for S in STEPS}
        self.reward_start = float(np.mean([x["mean_reward"] for x in m if x["step"] <= 5]))
        self.tests = tests

    def acc(self, step: int, test: str) -> float:
        return float(np.mean([self.correct[(step, *k)] for k in self.tests[test]]))

    def value(self, measure: str, S: int) -> float:
        if measure == "N":
            return float(self.signals[S])
        t = f"E2:d{measure[-1]}"
        g = self.acc(S, t) - self.acc(0, t)
        return g / self.signals[S] if measure.startswith("S_") else g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("runs", nargs="*")
    args = ap.parse_args()
    folders = [Path(r) for r in args.runs] or sorted(
        p for p in (ROOT / "runs/tree-v1").glob(f"rl-{MODEL}-ac_*_pool-G8-s*") if re.search(r"-s\d+$", p.name))
    tests = load_tests()
    runs = [Run(f, tests) for f in folders if (f / "summary.json").exists()]
    by: dict[str, dict[int, Run]] = {"A": {}, "C": {}}
    for r in runs:
        if r.seed in by[r.arm]:
            raise SystemExit(f"two runs of {r.arm} seed {r.seed}")
        by[r.arm][r.seed] = r
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    measures = [f"G_d{k}" for k in DEPTHS] + [f"S_d{k}" for k in DEPTHS] + ["N"]

    with (out / "measures.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed", "measure", "step", "value", "signals"])
        for a in by:
            for s, r in sorted(by[a].items()):
                for m in measures:
                    for S in STEPS:
                        w.writerow([a, s, m, S, f"{r.value(m, S):.6g}", r.signals[S]])

    def vals(a, m, S):
        return {s: r.value(m, S) for s, r in by[a].items()}

    def k_of(m):
        return 1e4 if m.startswith("S_") else 1

    L = ["# Experiment 2, A against C: analysis", "",
         f"Runs read: {len(runs)}. Measures and rule: the header of `scripts/ac_analysis.py`.", "",
         "| Arm | Seeds | Reward of steps 1-5 | E2 at step 0 (d2, d3, d4, d5) | Signal groups 1-250 |",
         "|---|---|---|---|---|"]
    for a in by:
        rs = list(by[a].values())
        e0 = ", ".join(f"{np.mean([r.acc(0, f'E2:d{k}') for r in rs]):.3f}" for k in DEPTHS)
        L.append(f"| {a} | {','.join(map(str, sorted(by[a])))} | {np.mean([r.reward_start for r in rs]):.3f} "
                 f"| {e0} | {np.mean([r.signals[250] for r in rs]):.0f} |")

    for S in STEPS:
        L += ["", f"## Step 0 to step {S}: A, C, C - A, and the rule", "",
              "| Measure | A mean (sd) | C mean (sd) | C - A | Noise | 2 se | All seeds | Verdict |",
              "|---|---|---|---|---|---|---|---|"]
        for m in measures:
            k = k_of(m)
            va, vc = vals("A", m, S), vals("C", m, S)
            if m == "N":
                se = 0.0
            else:
                t = f"E2:d{m[-1]}"
                p = float(np.mean([r.acc(S, t) for a in by for r in by[a].values()]))
                se = float(np.sqrt(p * (1 - p) / len(tests[t])))
                if m.startswith("S_"):
                    se /= float(np.mean([r.signals[S] for a in by for r in by[a].values()]))
            j = judge_late(vc, va, se)
            sd = lambda v: f"{np.std(list(v.values()), ddof=1) * k:.3f}"  # noqa: E731
            L.append(f"| {m} | {np.mean(list(va.values())) * k:+.3f} ({sd(va)}) | {np.mean(list(vc.values())) * k:+.3f} "
                     f"({sd(vc)}) | {j['diff'] * k:+.3f} | {j['noise'] * k:.3f} | {2 * j['se'] * k:.3f} "
                     f"| {j['all_seeds']} | {j['verdict']} |")
        L.append("")
        L.append("S_dK rows are times 10,000 (gain per 10,000 signal groups). N has no test, so its se is 0.")

    L += ["", "## Each arm against its start, step 250 (same rule, Y = the step-0 accuracy)", "",
          "| Arm | Measure | Mean change | Noise | 2 se | All seeds | Verdict |", "|---|---|---|---|---|---|---|"]
    for a in by:
        for kd in DEPTHS:
            t = f"E2:d{kd}"
            p = float(np.mean([r.acc(250, t) for r in by[a].values()]))
            j = judge_late(vals(a, f"G_d{kd}", 250), 0.0, float(np.sqrt(p * (1 - p) / len(tests[t]))))
            L.append(f"| {a} | G_d{kd} | {j['diff']:+.3f} | {j['noise']:.3f} | {2 * j['se']:.3f} | {j['all_seeds']} "
                     f"| {j['verdict']} |")
    L.append("")
    L.append("The confirming seed is seed 3, as in the comparison of A and C. The column All seeds applies the rule "
             "to all seeds.")

    L += ["", "## Paired counts, step 250: E2 problems where one arm has the higher share of seeds that solved it",
          "", "| Depth | C higher | A higher | Equal |", "|---|---|---|---|"]
    for kd in DEPTHS:
        hc = ha = eq = 0
        for es, pid in tests[f"E2:d{kd}"]:
            c = np.mean([r.correct[(250, es, pid)] for r in by["C"].values()])
            a_ = np.mean([r.correct[(250, es, pid)] for r in by["A"].values()])
            hc, ha, eq = hc + (c > a_), ha + (a_ > c), eq + (c == a_)
        L.append(f"| {kd} | {hc} | {ha} | {eq} |")

    (out / "report.md").write_text("\n".join(L) + "\n")
    print(f"wrote {out}/report.md, measures.csv ({len(runs)} runs)")


if __name__ == "__main__":
    main()
