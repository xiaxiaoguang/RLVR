"""Judge the grid and A against C on the larger tests of depths 3 and 4 (added after the runs were seen).

    python experiments/depth-passrate-grid/analysis/d34_analysis.py --out <new folder> [--eval-dir runs/tree-v1/eval_d34]

Reads, for each run folder runs/tree-v1/rl-pt-tree-mix-cf0.0035-s0-{grid,ac}_*-G8-s<seed>:
  - E2 at depth K at step 0 and at the final step, from the run's eval_problems.jsonl;
  - D3 and D4 of its final checkpoint from <eval-dir>/<run name>/steps.parquet (scripts/eval_ckpt.py), and the
    step-0 value of D3 and D4 from <eval-dir>/base/steps.parquet (the base model; greedy, the same for all seeds).
Measure P_dK: the change of greedy accuracy on E2 depth K and DK pooled (450 + 3,000 = 3,450 problems), from
step 0 to the final step (100 for the grid, 250 for A and C). The rule for "better" is judge_late of
rlvr/analysis.py (judge; the confirming seeds are the seeds above 2 that both arms have).
se = sqrt(p (1 - p) / 3,450), p = the mean accuracy at the final step of the arms compared.
Output in --out: report.md, values.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from rlvr.analysis import BANDS, MODEL, ROOT, arm_name, judge_late
from rlvr.io import read_jsonl

DEPTHS = (3, 4)


def dk_correct(path: Path, depth: int) -> dict[str, bool]:
    df = pd.read_parquet(path / "steps.parquet")
    df = df[df.eval_set == f"D{depth}"]
    return dict(zip(df.pid, df.correct.astype(bool)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-dir", default=str(ROOT / "runs/tree-v1/eval_d34"))
    args = ap.parse_args()
    ev = Path(args.eval_dir)
    base = {d: dk_correct(ev / "base", d) for d in DEPTHS}
    depth_of = {r["pid"]: r["depth"] for r in read_jsonl(ROOT / "data/tree-v1/eval/v1/E2.jsonl")}
    folders = sorted(p for p in (ROOT / "runs/tree-v1").glob(f"rl-{MODEL}-*_*-G8-s*")
                     if re.search(r"-(grid|ac)_.*-s\d+$", p.name) and (p / "summary.json").exists())
    val: dict[str, dict[int, dict]] = {}  # arm -> seed -> {depth: (change, acc at end)}
    rows = []
    for f in folders:
        s = json.loads((f / "summary.json").read_text())
        arm, seed, last = arm_name(s["dataset"]), s["seed"], s["steps"]
        e2 = {}
        for r in read_jsonl(f / "eval_problems.jsonl"):
            if r["eval_set"] == "E2" and r["step"] in (0, last):
                e2[(r["step"], r["pid"])] = (bool(r["correct"]), depth_of[r["pid"]])
        end = {d: dk_correct(ev / f.name, d) for d in DEPTHS}
        out = {}
        for d in DEPTHS:
            e2_pids = [p for (st, p), (_, dep) in e2.items() if st == 0 and dep == d]
            assert len(e2_pids) == 450 and len(end[d]) == len(base[d]) == 3000, (f.name, d)
            assert set(end[d]) == set(base[d])
            start = [e2[(0, p)][0] for p in e2_pids] + [base[d][p] for p in base[d]]
            now = [e2[(last, p)][0] for p in e2_pids] + [end[d][p] for p in base[d]]
            out[d] = (float(np.mean(now) - np.mean(start)), float(np.mean(now)))
            rows.append([arm, seed, f"P_d{d}", last, f"{out[d][0]:.6g}", f"{out[d][1]:.4f}",
                         f"{np.mean(list(end[d].values())) - np.mean(list(base[d].values())):.6g}"])
        val.setdefault(arm, {})[seed] = out
    o = Path(args.out)
    o.mkdir(parents=True, exist_ok=False)
    with (o / "values.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "seed", "measure", "final_step", "change_pooled", "acc_end_pooled", "change_Dk_only"])
        w.writerows(rows)

    def v(arm, d):
        return {s: x[d][0] for s, x in val[arm].items()}

    def se(arms, d):
        p = float(np.mean([x[d][1] for a in arms for x in val[a].values()]))
        return float(np.sqrt(p * (1 - p) / 3450))

    arms = [a for a in [f"d{k}H_{b}" for k in (2, 4) for b in BANDS] + ["A", "C"] if a in val]
    L = ["# Depths 3 and 4 on the larger tests (E2 depth K + DK, 3,450 problems; added after the runs)", "",
         f"Runs: {sum(len(x) for x in val.values())}. Measure and rule: the header of `scripts/d34_analysis.py`.",
         "", "## Change from step 0 to the final step: mean over seeds (sd, seeds)", "",
         "| Arm | P_d3 | P_d4 |", "|---|---|---|"]
    for a in arms:
        cells = [f"{np.mean(list(v(a, d).values())):+.3f} ({np.std(list(v(a, d).values()), ddof=1):.3f}, "
                 f"{len(v(a, d))})" for d in DEPTHS]
        L.append(f"| {a} | " + " | ".join(cells) + " |")
    L += ["", "## Comparisons of two arms", "", "| X | Y | Measure | X - Y | Noise | 2 se | All seeds | Verdict |",
          "|---|---|---|---|---|---|---|---|"]
    comps = [("C", "A", d) for d in DEPTHS]
    for k in (2, 4):
        row = [f"d{k}H_{b}" for b in BANDS]
        comps += [(row[i], row[j], d) for i in range(3) for j in range(i + 1, 3) for d in DEPTHS]
    for x, y, d in comps:
        if x in val and y in val:
            j = judge_late(v(x, d), v(y, d), se([x, y], d))
            L.append(f"| {x} | {y} | P_d{d} | {j['diff']:+.3f} | {j['noise']:.3f} | {2 * j['se']:.3f} "
                     f"| {j['all_seeds']} | {j['verdict']} |")
    L += ["", "## Each arm against its start", "", "| Arm | Measure | Mean change | Noise | 2 se | All seeds | Verdict |",
          "|---|---|---|---|---|---|---|"]
    for a in arms:
        for d in DEPTHS:
            j = judge_late(v(a, d), 0.0, se([a], d))
            L.append(f"| {a} | P_d{d} | {j['diff']:+.3f} | {j['noise']:.3f} | {2 * j['se']:.3f} | {j['all_seeds']} "
                     f"| {j['verdict']} |")
    (o / "report.md").write_text("\n".join(L) + "\n")
    print(f"wrote {o}/report.md, values.csv")


if __name__ == "__main__":
    main()
