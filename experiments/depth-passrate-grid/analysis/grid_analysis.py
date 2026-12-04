"""Judge the grid of depth and pass rate: the measures M1 to M5 and the rule for "better" (README.md beside run/).

    python experiments/depth-passrate-grid/analysis/grid_analysis.py --out <new folder> [run folders ...]

Without run folders it reads runs/tree-v1/rl-pt-tree-mix-cf0.0035-s0-grid_*-G8-s<seed> (no tag). The arm comes from
the dataset name in summary.json (grid_d4H_mid_s3 -> d4H_mid), the seed from summary.json. Test files come from
data/tree-v1/eval/v1/: cell.jsonl (field grid_cell), E2.jsonl (field depth) and D5.jsonl.

Measures, each a change of greedy accuracy from step 0 to step S (S = 50 and 100):
  M1    the arm's own cell test
  M1r   the mean of the three accuracies on the cell tests of the arm's depth (low, mid, high)
  M2    E2 at the training depth (450 problems)
  M3    one depth up: E2 depth 3 for depth-2 arms; E2 depth 5 and D5 pooled (1,950 problems) for depth-4 arms
  M4dK  E2 at each other depth K
  M5r   M1r / the number of groups with a signal in steps 1..S (signal_frac x prompts_per_step from metrics.jsonl)
  M5    M1 / the same number
  M1n   M1 / (1 - the step-0 accuracy of the own cell test): the share of the room that the arm gained. Added
        2026-12-02 after step 0 showed that the own cell tests start at .80 (d2H_mid), .89 (d4H_mid) and 1.00
        (the high arms), not near .5; it was not fixed before the runs. Undefined (nan) where the start is 1.
  M5n   M1n / the number of groups with a signal (also added after step 0)

The rule for "better" (one comparison, one measure, one step):
  noise   standard deviation over seeds (ddof 1), pooled over the two arms
  se      sampling error of the test: sqrt(p (1 - p) / n), p = the mean accuracy at step S of both arms; M1r takes
          sqrt(sum p_i (1 - p_i) / n_i) / 3 over its three tests; M5 and M5r divide the se of their gain by the mean
          number of signal groups of both arms. When the two arms use different tests (M1 and M5 of d2H_mid against
          d4H_mid), se is the root mean square of the two arms' se. M1n and M5n divide the se by the arm's room.
  pass    |difference of means| > 2 noise and > 2 se
  verdict on seeds 0-2: "candidate" if it passes. With seeds 3 and 4 in both arms: "result" if the candidate's sign
          equals the sign of (mean of seeds 3, 4 of X) - (mean of seeds 3, 4 of Y), else "not confirmed".
          The column all_seeds applies the rule to every seed. Fewer than 2 seeds in an arm: no verdict.
One arm against its start (P4, P5): the same rule, with Y = the step-0 accuracy (equal for every seed).
Paired counts (comparisons of two arms on the same test problems): for each problem the share of seeds of each arm
that solved it at step S; the counts of problems where X has the higher share and where Y has it (ties left out).
The shares of every problem go to shares.csv.

Outputs in --out: report.md (tables), measures.csv (one row per run, measure and step), shares.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from rlvr.analysis import BANDS, MODEL, ROOT, arm_of, depth_of, judge, load_tests
from rlvr.io import read_jsonl

STEPS = (50, 100)
BASE = {"M5": "M1", "M5r": "M1r", "M1n": "M1", "M5n": "M1"}  # measure -> the measure whose tests it uses
PER_SIGNAL = ("M5", "M5r", "M5n")
PER_ROOM = ("M1n", "M5n")


def measure_tests(arm: str) -> dict[str, list[str]]:
    """Measure -> the test names it averages (M1r: three tests, unweighted mean; others: one test)."""
    d = depth_of(arm)
    out = {"M1": [f"cell:{arm}"], "M1r": [f"cell:d{d}H_{b}" for b in BANDS], "M2": [f"E2:d{d}"],
           "M3": ["E2:d3"] if d == 2 else ["E2d5+D5"]}
    for k in (2, 3, 4, 5):
        if k not in (d, d + 1):
            out[f"M4d{k}"] = [f"E2:d{k}"]
    return out


class Run:
    def __init__(self, folder: Path, tests: dict):
        s = json.loads((folder / "summary.json").read_text())
        self.folder, self.arm, self.seed = folder, arm_of(s["dataset"]), s["seed"]
        self.correct: dict[tuple, bool] = {}  # (step, eval_set, pid) -> correct
        for r in read_jsonl(folder / "eval_problems.jsonl"):
            self.correct[(r["step"], r["eval_set"], r["pid"])] = bool(r["correct"])
        m = read_jsonl(folder / "metrics.jsonl")
        self.signals = {S: sum(round(x["signal_frac"] * s["prompts_per_step"]) for x in m if x["step"] <= S)
                        for S in STEPS}
        self.reward_start = float(np.mean([x["mean_reward"] for x in m if x["step"] <= 5]))
        self.tests = tests

    def acc(self, step: int, test: str) -> float:
        return float(np.mean([self.correct[(step, *k)] for k in self.tests[test]]))

    def value(self, measure: str, step: int) -> tuple[float, float]:
        """(change from step 0 to `step`, accuracy at `step`) of a measure; M5/M5r give gain / signals."""
        base = BASE.get(measure, measure)
        names = measure_tests(self.arm)[base]
        now = float(np.mean([self.acc(step, t) for t in names]))
        start = float(np.mean([self.acc(0, t) for t in names]))
        gain = now - start
        if measure in PER_ROOM:
            gain = gain / (1 - start) if start < 1 else float("nan")
        return (gain / self.signals[step] if measure in PER_SIGNAL else gain), now


def se_of(measure: str, arm: str, p_by_test: dict[str, float], tests: dict, signals: float,
          room: float = 1.0) -> float:
    base = BASE.get(measure, measure)
    names = measure_tests(arm)[base]
    se = np.sqrt(sum(p_by_test[t] * (1 - p_by_test[t]) / len(tests[t]) for t in names)) / len(names)
    se = se / room if measure in PER_ROOM else se
    return se / signals if measure in PER_SIGNAL else se


def plain(v, k=1.0):
    return "" if v is None else f"{v * k:.3f}"


def fmt(v, nd=3):
    return "" if v is None else (f"{v:+.{nd}f}" if isinstance(v, float) else str(v))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("runs", nargs="*")
    args = ap.parse_args()
    folders = [Path(r) for r in args.runs] or sorted(
        p for p in (ROOT / "runs/tree-v1").glob(f"rl-{MODEL}-grid_*-G8-s*") if re.search(r"-s\d+$", p.name))
    folders = [f for f in folders if (f / "summary.json").exists()]
    tests = load_tests()
    runs = [Run(f, tests) for f in folders]
    by_arm: dict[str, dict[int, Run]] = {}
    for r in runs:
        if r.seed in by_arm.setdefault(r.arm, {}):
            raise SystemExit(f"two runs of {r.arm} seed {r.seed}: {r.folder} and {by_arm[r.arm][r.seed].folder}")
        by_arm[r.arm][r.seed] = r
    arms = [f"d{d}H_{b}" for d in (2, 4) for b in BANDS if f"d{d}H_{b}" in by_arm]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)

    measures = ["M1", "M1r", "M2", "M3", "M4d2", "M4d3", "M4d4", "M4d5", "M5", "M5r", "M1n", "M5n"]
    with (out / "measures.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed", "measure", "step", "change", "acc_at_step", "signals"])
        for a in arms:
            for s, r in sorted(by_arm[a].items()):
                for m in measures:
                    if BASE.get(m, m) not in measure_tests(a):
                        continue
                    for S in STEPS:
                        ch, now = r.value(m, S)
                        w.writerow([a, s, m, S, f"{ch:.6g}", f"{now:.4f}", r.signals[S]])

    def vals(arm, m, S):
        return {s: r.value(m, S)[0] for s, r in by_arm[arm].items()}

    def mean_acc(arm_list, S):
        """test -> mean accuracy at step S over the runs of the given arms."""
        rs = [r for a in arm_list for r in by_arm[a].values()]
        return {t: float(np.mean([r.acc(S, t) for r in rs])) for t in tests}

    def room(arm):
        return 1 - next(iter(by_arm[arm].values())).acc(0, f"cell:{arm}")

    def sig(arm_list, S):
        return float(np.mean([r.signals[S] for a in arm_list for r in by_arm[a].values()]))

    L = ["# Grid of depth and pass rate: analysis", "",
         f"Runs read: {len(runs)}. Rule and measures: the header of `scripts/grid_analysis.py`.", "",
         "## Arms", "", "| Arm | Seeds | Reward of steps 1-5 | Signal groups 1-50 | Signal groups 1-100 |",
         "|---|---|---|---|---|"]
    for a in arms:
        rs = by_arm[a].values()
        L.append(f"| {a} | {','.join(str(s) for s in sorted(by_arm[a]))} | {np.mean([r.reward_start for r in rs]):.3f} "
                 f"| {np.mean([r.signals[50] for r in rs]):.0f} | {np.mean([r.signals[100] for r in rs]):.0f} |")

    for S in STEPS:
        L += ["", f"## Measures, step 0 to step {S}: mean over seeds (standard deviation, number of seeds)", "",
              "| Arm | " + " | ".join(measures) + " |", "|---|" + "---|" * len(measures)]
        for a in arms:
            cells = []
            for m in measures:
                if BASE.get(m, m) not in measure_tests(a):
                    cells.append("")
                    continue
                v = list(vals(a, m, S).values())
                k = 1e4 if m in PER_SIGNAL else 1
                sd = f"{np.std(v, ddof=1) * k:.3f}" if len(v) > 1 else "-"
                cells.append(f"{np.mean(v) * k:+.3f} ({sd}, {len(v)})")
            L.append(f"| {a} | " + " | ".join(cells) + " |")
        L.append("")
        L.append("M5, M5r and M5n are shown times 10,000 (gain per 10,000 signal groups). M1n and M5n were added "
                 "after step 0 was seen (header of the script); nan = no room (start 1.00).")

    # Comparisons of two arms: (X, step of X, Y, step of Y, measures, same tests?)
    comps = []
    for d in (2, 4):
        row = [f"d{d}H_{b}" for b in BANDS]
        for i in range(3):
            for j in range(i + 1, 3):
                if row[i] in by_arm and row[j] in by_arm:
                    comps.append((row[i], 100, row[j], 100, ["M1r", "M2", "M3", "M5r"], True))
    if "d2H_mid" in by_arm and "d4H_mid" in by_arm:
        comps.append(("d2H_mid", 100, "d4H_mid", 100, ["M1", "M5", "M1n", "M5n"], False))
    for few, others in (("d2H_low", ("d2H_mid", "d2H_high")), ("d4H_high", ("d4H_mid", "d4H_low"))):
        for o in others:
            if few in by_arm and o in by_arm:
                comps.append((few, 50, o, 100, ["M1r", "M2", "M5r"], True))

    verdicts = {}
    L += ["", "## Comparisons of two arms", "",
          "| X (step) | Y (step) | Measure | X - Y, all seeds | Noise | 2 se | All seeds | Verdict |",
          "|---|---|---|---|---|---|---|---|"]
    for x, sx, y, sy, ms, _ in comps:
        for m in ms:
            if BASE.get(m, m) == "M1":  # different tests: root mean square of the two arms' se
                se = float(np.sqrt(np.mean([se_of(m, a, mean_acc([a], st), tests, sig([x, y], 100), room(a)) ** 2
                                            for a, st in ((x, sx), (y, sy))])))
            else:
                p = {t: (mean_acc([x], sx)[t] + mean_acc([y], sy)[t]) / 2 for t in tests}
                se = se_of(m, x, p, tests, (sig([x], sx) + sig([y], sy)) / 2)
            j = judge(vals(x, m, sx), vals(y, m, sy), se)
            verdicts[(x, sx, y, sy, m)] = j
            k = 1e4 if m in PER_SIGNAL else 1
            L.append(f"| {x} ({sx}) | {y} ({sy}) | {m} | {fmt(j['diff'] and j['diff'] * k)} "
                     f"| {plain(j['noise'], k)} | {2 * j['se'] * k:.3f} | {j['all_seeds']} | {j['verdict']} |")
    L.append("")
    L.append("M5, M5r and M5n rows are times 10,000. M1n and M5n were added after step 0 was seen.")

    L += ["", "## One arm against its start (P4, P5), step 100", "",
          "| Arm | Measure | Mean change | Noise | 2 se | All seeds | Verdict |", "|---|---|---|---|---|---|---|"]
    for a in arms:
        for m in [k for k in measure_tests(a) if k.startswith(("M3", "M4"))]:
            j = judge(vals(a, m, 100), 0.0, se_of(m, a, mean_acc([a], 100), tests, 1.0))
            L.append(f"| {a} | {m} | {fmt(j['diff'])} | {plain(j['noise'])} | {2 * j['se']:.3f} | {j['all_seeds']} "
                     f"| {j['verdict']} |")

    differ = lambda v: v["verdict"] in ("candidate", "result")  # noqa: E731
    band_pairs_differ = [k for k, v in verdicts.items() if k[4] == "M1r" and k[1] == k[3] == 100 and differ(v)]
    L += ["", "## \"About equal\" (P2, P3)", "",
          f"Pairs of bands of one depth that differ on M1r at step 100: {len(band_pairs_differ)}"
          + (f" ({', '.join(f'{k[0]}-{k[2]}' for k in band_pairs_differ)})" if band_pairs_differ else "") + "."]
    for k, v in verdicts.items():
        if k[4] in PER_SIGNAL and k[1] == k[3] == 100:
            what = ("differ" if differ(v) else "about equal" if band_pairs_differ
                    else "the setup cannot show a difference")
            L.append(f"- {k[0]} against {k[2]} on {k[4]}: {what} ({v['verdict']}).")

    with (out / "shares.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "x_step", "y", "y_step", "test", "eval_set", "pid", "share_x", "share_y", "n_x", "n_y"])
        L += ["", "## Paired counts: problems where one arm has the higher share of seeds that solved it", "",
              "| X (step) | Y (step) | Test | X higher | Y higher | Equal |", "|---|---|---|---|---|---|"]
        for x, sx, y, sy, ms, same in comps:
            if not same:
                continue
            names = sorted({t for m in ms if m not in PER_SIGNAL + PER_ROOM for t in measure_tests(x)[m]})
            for t in names:
                hx = hy = eq = 0
                for es, pid in tests[t]:
                    a = np.mean([r.correct[(sx, es, pid)] for r in by_arm[x].values()])
                    b = np.mean([r.correct[(sy, es, pid)] for r in by_arm[y].values()])
                    hx, hy, eq = hx + (a > b), hy + (b > a), eq + (a == b)
                    w.writerow([x, sx, y, sy, t, es, pid, f"{a:.3f}", f"{b:.3f}", len(by_arm[x]), len(by_arm[y])])
                L.append(f"| {x} ({sx}) | {y} ({sy}) | {t} | {hx} | {hy} | {eq} |")

    (out / "report.md").write_text("\n".join(L) + "\n")
    print(f"wrote {out}/report.md, measures.csv, shares.csv ({len(runs)} runs, arms {arms})")


if __name__ == "__main__":
    main()
