"""G2 of README.md beside analysis/: does a half-and-half mix of D-mid and E-mid keep the depth-2 gain and avoid the
depth-4 loss of depth-2-only training?

    .venv/bin/python experiments/depth-followup/analysis/g2_analysis.py --out <new folder> [--fig <folder>]

Runs (runs/tree-v1/rl-pt-tree-mix-cf0.0035-s0-<stem>-G8-s<seed>):
  mix      fu_mix_mid_s{0,1,2}      534 problems of grid_d2H_mid_s<s> + 534 of grid_d4H_mid_s<s>
  d2H_mid  grid_d2H_mid_s{0..4}     D-mid; seeds 0-2 for every G2 comparison, 0-4 only for the check below
  d4H_mid  grid_d4H_mid_s{0..4}     E-mid; the same
Inputs per run: eval_problems.jsonl (greedy; steps 0, 25, 50, 75, 100 for the cell tests, 0 and 100 for E2 and D5),
  runs/tree-v1/eval_d34/<run>/steps.parquet (D3, D4 of the final checkpoint; base/ for step 0, via
  d34_analysis.dk_correct), rollouts.jsonl (signal groups per depth, via followup_signals.signals; draws per depth),
  metrics.jsonl (the grid's signal count, via grid_analysis.Run).

Measures (README.md § What all four share and § G2; each a change from step 0 to step 100):
  M1r_d2   mean of the accuracies on the three depth-2 cell tests (primary)
  P_d4     E2 depth 4 + D4 pooled, 3,450 problems (primary)
  M1r_d4   the same as M1r_d2 on the depth-4 cell tests (followup_analysis.py header: "M1r ... on the depth-4 row")
  M1_d2mid, M1_d4mid   the two middle cell tests (200 problems each)
  E2_d2    E2 depth 2 (450);  P_d3  E2 depth 3 + D3 (3,450);  M3  E2 depth 5 + D5 (1,950)
  S5       mean number of leading correct step lines (n_correct) on E2 depth 5 + D5 (as z5_step_score.py)
  N2, N4   signal groups on depth-2 / depth-4 problems, steps 1-100: groups whose 8 answers have both right and wrong
           final answers (followup_signals.signals, "binary_d<K>"). For the binary runs this equals the grid's
           round(signal_frac x 64); the script asserts it for every run.
The rule (rlvr.analysis.judge), on seeds 0-2 only (both arms cut to seeds 0-2), so every verdict is at most
  "candidate". se, as the grid scripts compute it: accuracy se = sqrt(sum_g p_g (1 - p_g) / n_g) / G over the G
  tests a measure averages (G = 3 for M1r, else 1), p_g = the mean over arms of each arm's mean accuracy at step 100
  (one arm against its start: that arm's); S5 se = sd / sqrt(1,950), sd = root mean square over the runs compared
  of the per-problem sd (ddof 1) at step 100.
Pre-registered comparisons (README § G2): 1. mix against its start on M1r_d2; 2. mix against D-mid on M1r_d2 and the
  ratio mix / D-mid (ratio of the seed means); 3. mix against its start on P_d4; 4. mix against D-mid on P_d4;
  5. mix against E-mid on P_d4. Secondary measures: the mix against its start, D-mid and E-mid (no predictions).

Choices not fixed by the README (all made before any G2 number was computed; the summary.json of mix seed 0, with
its step-0 and step-100 test means, had been opened while reading the file layout):
  - Comparison 2's ratio is the ratio of the seed means (seeds 0-2); per-seed ratios (mix seed s over D-mid seed s,
    the set it was cut from) are in values.csv.
  - Secondary measures are compared with the start, D-mid and E-mid, each with the rule; no prediction.
  - S5 between two arms: sd is the root mean square over the runs of both arms (z5_step_score.py has only the
    against-start case).
  - Check: the same code path recomputes the grid's 5-seed means of D-mid M1r_d2 (+.246), D-mid P_d4 (-.055) and
    E-mid P_d4 (+.036) and stops unless they round to the reported values
    (grid_30runs/report.md, d34_38runs/report.md of the grid's analysis).
  - The figure (test depths 2-5 with E2 at depth 2, P_d3, P_d4, M3) was chosen before the numbers were seen.
Choice made AFTER seeing the G2 numbers:
  - Supplementary row "2s": the mix against 0.5 x D-mid on M1r_d2 with the rule and comparison 2's se, added after
    the ratio (.56) was seen, to ask whether "ratio .5 or more" clears the test's sampling error.

Carry-over (NOT pre-registered; asked after F1 found that per-signal values from single-depth runs do not carry
over to mixed runs). Each prediction pairs mix seed s with the D-mid and E-mid runs of seed s (the sets it was cut
from):
  a. Signal groups: predicted N_K = (mix draws at depth K) x (single arm's N / 6,400 draws). Observed / predicted.
  b. Linear additive model (F1's part 4): gain_m = b_m2 N2 + b_m4 N4 with b_mK = (single depth-K arm's gain on m) /
     (its N). Predicted mix gain on each measure m; judged as mix against the prediction (rule as a guide only).
  c. Dose-matched own depth: the single arm's M1r at its own depth, read off its gain curve (steps 0, 25, ..., 100,
     linear interpolation in its cumulative signal count) at the mix's N_K; against the mix's M1r at depth K. A
     second row matches on draws instead (the single arm's draws at step S are 64 S), added after (a) showed that
     the mix gets more signal groups per draw than the single arms.
  d. Rates: 1,000 x M1r_dK / N_K of the mix and of the single arm (F1's measure).

Outputs: in --out (must not exist): report.md, values.csv (one row per run and measure), comparisons.csv. In --fig:
g2_depth_profile.csv, .png, .pdf (change in accuracy at test depths 2-5: E2_d2, P_d3, P_d4, M3; per seed and mean).
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT_ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT_))
sys.path.insert(0, str(ROOT_ / "experiments/depth-passrate-grid/analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from d34_analysis import dk_correct  # noqa: E402
from followup_signals import signals  # noqa: E402
from grid_analysis import Run  # noqa: E402
from rlvr.analysis import ARM_COLOR, BANDS, MODEL, ROOT, RUNS, judge, load_tests, plot_style  # noqa: E402
from rlvr.io import read_jsonl  # noqa: E402

STEMS = {"mix": "fu_mix_mid_s{s}", "d2H_mid": "grid_d2H_mid_s{s}", "d4H_mid": "grid_d4H_mid_s{s}"}
SEEDS = {"mix": (0, 1, 2), "d2H_mid": (0, 1, 2, 3, 4), "d4H_mid": (0, 1, 2, 3, 4)}
G2_SEEDS = (0, 1, 2)
LABEL = {"mix": "mix (D-mid + E-mid)", "d2H_mid": "D-mid (depth 2)", "d4H_mid": "E-mid (depth 4)"}
COLOR = {"mix": "#CC79A7", "d2H_mid": ARM_COLOR["d2H_mid"], "d4H_mid": ARM_COLOR["d4H_mid"]}
MEASURES = ["M1r_d2", "P_d4", "M1r_d4", "M1_d2mid", "M1_d4mid", "E2_d2", "P_d3", "M3", "S5"]
CURVE_STEPS = (0, 25, 50, 75, 100)
DRAWS = 6400  # 100 steps x 64 groups
CHECK = [("d2H_mid", "M1r_d2", 0.246), ("d2H_mid", "P_d4", -0.055), ("d4H_mid", "P_d4", 0.036)]


class G2Run:
    """One run: per measure the list of test groups, each (start values, end values) as arrays over problems."""

    def __init__(self, arm: str, seed: int, tests: dict, base_dk: dict):
        self.arm, self.seed = arm, seed
        self.folder = RUNS / f"rl-{MODEL}-{STEMS[arm].format(s=seed)}-G8-s{seed}"
        self.run = Run(self.folder, tests)  # grid code: greedy correct flags and the grid's signal count
        c = self.run.correct

        def flags(step, test):
            return np.array([c[(step, *k)] for k in tests[test]], float)

        g: dict[str, list] = {}
        for d in (2, 4):
            g[f"M1r_d{d}"] = [(flags(0, f"cell:d{d}H_{b}"), flags(100, f"cell:d{d}H_{b}")) for b in BANDS]
            g[f"M1_d{d}mid"] = [(flags(0, f"cell:d{d}H_mid"), flags(100, f"cell:d{d}H_mid"))]
        g["E2_d2"] = [(flags(0, "E2:d2"), flags(100, "E2:d2"))]
        g["M3"] = [(flags(0, "E2d5+D5"), flags(100, "E2d5+D5"))]
        ev = ROOT / "runs/tree-v1/eval_d34" / self.folder.name
        for d in (3, 4):  # as d34_analysis.py: E2 depth d from the run, Dd at step 0 from the base model
            end = dk_correct(ev, d)
            assert set(end) == set(base_dk[d]) and len(end) == 3000, (self.folder.name, d)
            pids = sorted(base_dk[d])
            g[f"P_d{d}"] = [(np.concatenate([flags(0, f"E2:d{d}"), [base_dk[d][p] for p in pids]]).astype(float),
                             np.concatenate([flags(100, f"E2:d{d}"), [end[p] for p in pids]]).astype(float))]
        sc = {(r["step"], r["eval_set"], r["pid"]): r["n_correct"] for r in read_jsonl(self.folder / "eval_problems.jsonl")
              if r["step"] in (0, 100) and r["eval_set"] in ("E2", "D5")}
        g["S5"] = [tuple(np.array([sc[(st, *k)] for k in tests["E2d5+D5"]], float) for st in (0, 100))]
        self.groups = g
        # M1r curves at each depth for the carry-over part (c)
        self.curve = {d: [float(np.mean([flags(st, f"cell:d{d}H_{b}").mean() for b in BANDS])) for st in CURVE_STEPS]
                      for d in (2, 4)}
        # signal groups per depth, cumulative at the curve steps; draws per depth
        sg = signals(self.folder, steps=CURVE_STEPS[1:])
        self.n = {d: [0] + [sg[S].get(f"binary_d{d}", 0) for S in CURVE_STEPS[1:]] for d in (2, 4)}
        total = sg[100]["binary"]
        assert total == sg[100]["logged"] == self.run.signals[100], (self.folder.name, total, self.run.signals[100])
        self.draws = Counter(r["depth"] for r in read_jsonl(self.folder / "rollouts.jsonl"))
        assert sum(self.draws.values()) == DRAWS, (self.folder.name, self.draws)

    def change(self, m: str) -> float:
        return float(np.mean([e.mean() - s.mean() for s, e in self.groups[m]]))

    def start(self, m: str) -> float:
        return float(np.mean([s.mean() for s, _ in self.groups[m]]))


def se_of(m: str, arm_runs: list[list[G2Run]]) -> float:
    """se of measure m for the arms compared (each a list of runs); see the header."""
    if m == "S5":
        sd = np.sqrt(np.mean([r.groups[m][0][1].var(ddof=1) for rs in arm_runs for r in rs]))
        return float(sd / np.sqrt(len(arm_runs[0][0].groups[m][0][1])))
    G = len(arm_runs[0][0].groups[m])
    terms = []
    for i in range(G):
        p = np.mean([np.mean([r.groups[m][i][1].mean() for r in rs]) for rs in arm_runs])
        terms.append(p * (1 - p) / len(arm_runs[0][0].groups[m][i][1]))
    return float(np.sqrt(sum(terms)) / G)


def f(v, nd=3, sign=True):
    return "" if v is None else (f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", default=str(ROOT / "figures/depth-followup"))
    a = ap.parse_args()
    out = Path(a.out)

    tests = load_tests()
    base = ROOT / "runs/tree-v1/eval_d34/base"
    base_dk = {d: dk_correct(base, d) for d in (3, 4)}
    runs = {arm: {s: G2Run(arm, s, tests, base_dk) for s in SEEDS[arm]} for arm in STEMS}
    every = [r for rs in runs.values() for r in rs.values()]
    for m in MEASURES:  # step 0 is the same greedy base model in every run
        st = {round(r.start(m), 12) for r in every}
        assert len(st) == 1, (m, st)

    # check: the grid's 5-seed means through this code path
    check_lines = []
    for arm, m, want in CHECK:
        got = float(np.mean([r.change(m) for r in runs[arm].values()]))
        assert round(got, 3) == want, (arm, m, got, want)
        check_lines.append(f"- {arm} {m}, seeds 0-4: {got:+.4f} (grid report: {want:+.3f})")

    def vals(arm, m, seeds=G2_SEEDS):
        return {s: runs[arm][s].change(m) for s in seeds}

    def rs(arm, seeds=G2_SEEDS):
        return [runs[arm][s] for s in seeds]

    out.mkdir(parents=True, exist_ok=False)
    with (out / "values.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "seed", "measure", "start", "change", "end"])
        for arm in STEMS:
            for s, r in runs[arm].items():
                for m in MEASURES:
                    w.writerow([arm, s, m, f"{r.start(m):.6g}", f"{r.change(m):.6g}", f"{r.start(m) + r.change(m):.6g}"])
                for d in (2, 4):
                    w.writerow([arm, s, f"N{d}", "", r.n[d][-1], ""])
                    w.writerow([arm, s, f"draws_d{d}", "", r.draws.get(d, 0), ""])
            if arm == "mix":
                for s in G2_SEEDS:
                    ratio = runs["mix"][s].change("M1r_d2") / runs["d2H_mid"][s].change("M1r_d2")
                    w.writerow(["mix/d2H_mid", s, "M1r_d2_ratio", "", f"{ratio:.6g}", ""])

    comp_rows = []

    def compare(no, x, y, m, prediction, part="pre-registered"):
        xv = vals(x, m)
        if y == "start":
            yv, se = 0.0, se_of(m, [rs(x)])
        else:
            yv, se = vals(y, m), se_of(m, [rs(x), rs(y)])
        j = judge(xv, yv, se)
        mx = float(np.mean(list(xv.values())))
        my = 0.0 if y == "start" else float(np.mean(list(yv.values())))
        row = {"part": part, "no": no, "x": x, "y": y, "measure": m, "n_seeds": f"{len(xv)}"
               + ("" if y == "start" else f"+{len(yv)}"), "mean_x": mx, "mean_y": my, "diff": j["diff"],
               "noise": j["noise"], "two_se": 2 * se, "verdict": j["verdict"], "prediction": prediction}
        comp_rows.append(row)
        return row

    c1 = compare("1", "mix", "start", "M1r_d2", "positive, passes")
    c2 = compare("2", "mix", "d2H_mid", "M1r_d2", "mix smaller; ratio mix / D-mid .5 or more")
    c3 = compare("3", "mix", "start", "P_d4", "no loss: not a negative candidate")
    c4 = compare("4", "mix", "d2H_mid", "P_d4", "mix larger, passes")
    c5 = compare("5", "mix", "d4H_mid", "P_d4", "none")
    ratio = c2["mean_x"] / c2["mean_y"]
    held = {
        "1": c1["verdict"] == "candidate" and c1["diff"] > 0,
        "2": ratio >= 0.5,
        "3": not (c3["verdict"] == "candidate" and c3["diff"] < 0),
        "4": c4["verdict"] == "candidate" and c4["diff"] > 0,
    }
    half = judge(vals("mix", "M1r_d2"), {k: 0.5 * v for k, v in vals("d2H_mid", "M1r_d2").items()},
                 se_of("M1r_d2", [rs("mix"), rs("d2H_mid")]))
    comp_rows.append({"part": "supplementary (after seeing data)", "no": "2s", "x": "mix", "y": "0.5 x d2H_mid",
                      "measure": "M1r_d2", "n_seeds": "3+3", "mean_x": c2["mean_x"], "mean_y": 0.5 * c2["mean_y"],
                      "diff": half["diff"], "noise": half["noise"], "two_se": 2 * half["se"],
                      "verdict": half["verdict"], "prediction": "is the ratio .5 or more by the rule's bar?"})
    for m in MEASURES[2:]:
        for y in ("start", "d2H_mid", "d4H_mid"):
            compare("sec", "mix", y, m, "none (secondary)", part="secondary")
    for y in ("d2H_mid", "d4H_mid"):  # the two references against their start, for context
        for m in ("M1r_d2", "P_d4"):
            compare("ctx", y, "start", m, "context (grid arms, seeds 0-2)", part="context")

    # ---- carry-over (not pre-registered) ----
    single = {2: "d2H_mid", 4: "d4H_mid"}
    co_sig = []  # (depth, seed, draws, observed, predicted)
    for d in (2, 4):
        for s in G2_SEEDS:
            mr, sr = runs["mix"][s], runs[single[d]][s]
            co_sig.append((d, s, mr.draws[d], mr.n[d][-1], mr.draws[d] * sr.n[d][-1] / DRAWS))
    pred_lin = {}  # measure -> seed -> predicted gain
    weights = {}
    for s in G2_SEEDS:
        mr = runs["mix"][s]
        w2 = mr.n[2][-1] / runs["d2H_mid"][s].n[2][-1]
        w4 = mr.n[4][-1] / runs["d4H_mid"][s].n[4][-1]
        weights[s] = (w2, w4)
        for m in MEASURES:
            pred_lin.setdefault(m, {})[s] = w2 * runs["d2H_mid"][s].change(m) + w4 * runs["d4H_mid"][s].change(m)
    lin_rows = []
    for m in MEASURES:
        j = judge(vals("mix", m), pred_lin[m], se_of(m, [rs("mix")]))
        lin_rows.append((m, np.mean(list(vals("mix", m).values())), np.mean(list(pred_lin[m].values())), j))
        comp_rows.append({"part": "carry-over (not pre-registered)", "no": "b", "x": "mix", "y": "linear prediction",
                          "measure": m, "n_seeds": "3+3", "mean_x": lin_rows[-1][1], "mean_y": lin_rows[-1][2],
                          "diff": j["diff"], "noise": j["noise"], "two_se": 2 * j["se"], "verdict": j["verdict"],
                          "prediction": "descriptive"})
    dose_rows = []
    for d in (2, 4):
        mixv, matched, by_draws = {}, {}, {}
        for s in G2_SEEDS:
            mr, sr = runs["mix"][s], runs[single[d]][s]
            gains = np.array(sr.curve[d]) - sr.curve[d][0]
            assert mr.n[d][-1] <= sr.n[d][-1], (d, s, "mix count beyond the single arm's curve")
            matched[s] = float(np.interp(mr.n[d][-1], sr.n[d], gains))
            by_draws[s] = float(np.interp(mr.draws[d], [64 * st for st in CURVE_STEPS], gains))
            mixv[s] = mr.change(f"M1r_d{d}")
        for how, ref in (("signal groups", matched), ("draws", by_draws)):
            j = judge(mixv, ref, se_of(f"M1r_d{d}", [rs("mix")]))
            dose_rows.append((d, how, np.mean(list(mixv.values())), np.mean(list(ref.values())), j))
            comp_rows.append({"part": "carry-over (not pre-registered)", "no": "c", "x": "mix",
                              "y": f"{single[d]} at the mix's depth-{d} {how}", "measure": f"M1r_d{d}",
                              "n_seeds": "3+3", "mean_x": dose_rows[-1][2], "mean_y": dose_rows[-1][3],
                              "diff": j["diff"], "noise": j["noise"], "two_se": 2 * j["se"], "verdict": j["verdict"],
                              "prediction": "descriptive"})
    rate_rows = []
    for d in (2, 4):
        mx = {s: 1000 * runs["mix"][s].change(f"M1r_d{d}") / runs["mix"][s].n[d][-1] for s in G2_SEEDS}
        sx = {s: 1000 * runs[single[d]][s].change(f"M1r_d{d}") / runs[single[d]][s].n[d][-1] for s in G2_SEEDS}
        nbar = np.mean([runs[a][s].n[d][-1] for a in ("mix", single[d]) for s in G2_SEEDS])
        j = judge(mx, sx, 1000 * se_of(f"M1r_d{d}", [rs("mix"), rs(single[d])]) / nbar)
        rate_rows.append((d, np.mean(list(mx.values())), np.mean(list(sx.values())), j))
        comp_rows.append({"part": "carry-over (not pre-registered)", "no": "d", "x": "mix", "y": single[d],
                          "measure": f"rate_d{d} (M1r_d{d} per 1,000 N{d})", "n_seeds": "3+3",
                          "mean_x": rate_rows[-1][1], "mean_y": rate_rows[-1][2], "diff": j["diff"],
                          "noise": j["noise"], "two_se": 2 * j["se"], "verdict": j["verdict"],
                          "prediction": "descriptive"})

    keys = ["part", "no", "x", "y", "measure", "n_seeds", "mean_x", "mean_y", "diff", "noise", "two_se", "verdict",
            "prediction"]
    with (out / "comparisons.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        for r in comp_rows:
            w.writerow([f"{r[k]:.6g}" if isinstance(r[k], float) else r[k] for k in keys])

    # ---- report ----
    def msd(arm, m, seeds=G2_SEEDS):
        v = list(vals(arm, m, seeds).values())
        return f"{np.mean(v):+.3f} ({np.std(v, ddof=1):.3f}, {len(v)})"

    def ctab(rows):
        L = ["| No. | X | Y | Measure | Mean X | Mean Y | X - Y | Noise | 2 se | Verdict | Prediction |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['no']} | {r['x']} | {r['y']} | {r['measure']} | {f(r['mean_x'])} | {f(r['mean_y'])} "
                     f"| {f(r['diff'])} | {f(r['noise'], sign=False)} | {r['two_se']:.3f} | {r['verdict']} "
                     f"| {r['prediction']} |")
        return L

    L = ["# G2: the mixed set (half D-mid, half E-mid)", "",
         "Script, measures, rule and choices: the header of `experiments/depth-followup/analysis/g2_analysis.py`. "
         "Pre-registration: `experiments/depth-followup/README.md` § G2. Every G2 comparison uses seeds 0-2 of both "
         "arms, so every verdict is at most a **candidate**; no seeds 3 and 4 of the mix exist to confirm it.", "",
         "## Check: the grid's numbers through this code path", ""] + check_lines + [
         "", "Step 0 is the same in every run, for every measure (asserted).", "",
         "## Measures, step 0 to step 100: mean (sd, seeds), seeds 0-2", "",
         "| Measure | Start | mix | D-mid | E-mid |", "|---|---|---|---|---|"]
    for m in MEASURES:
        L.append(f"| {m} | {runs['mix'][0].start(m):.3f} | {msd('mix', m)} | {msd('d2H_mid', m)} | {msd('d4H_mid', m)} |")
    L += ["", "S5 is in step lines; all others are changes of accuracy.", "",
          "## Signal groups, steps 1-100: mean (sd, seeds), seeds 0-2", "",
          "| Arm | Draws at depth 2 | Draws at depth 4 | N2 | N4 | N2 + N4 |", "|---|---|---|---|---|---|"]
    for arm in STEMS:
        cells = []
        for key in (lambda r: r.draws.get(2, 0), lambda r: r.draws.get(4, 0), lambda r: r.n[2][-1],
                    lambda r: r.n[4][-1], lambda r: r.n[2][-1] + r.n[4][-1]):
            v = [key(r) for r in rs(arm)]
            cells.append(f"{np.mean(v):.0f} ({np.std(v, ddof=1):.0f}, 3)")
        L.append(f"| {LABEL[arm]} | " + " | ".join(cells) + " |")
    L += ["", "## Pre-registered comparisons (README § G2)", ""] + ctab([r for r in comp_rows if r["part"] == "pre-registered"])
    L += ["", f"Ratio mix / D-mid on M1r_d2 (ratio of the seed means, seeds 0-2): **{ratio:.2f}** "
          f"(per seed, mix s / D-mid s: "
          + ", ".join(f"{runs['mix'][s].change('M1r_d2') / runs['d2H_mid'][s].change('M1r_d2'):.2f}" for s in G2_SEEDS)
          + "). Predicted: .5 or more.", "",
          f"Supplementary, chosen after seeing the ratio: mix against 0.5 x D-mid on M1r_d2, by the rule: "
          f"{half['diff']:+.3f}, noise {half['noise']:.3f}, 2 se {2 * half['se']:.3f}: {half['verdict']}.", "",
          "Predictions: " + "; ".join(f"{k}: {'holds' if v else 'does not hold'}" for k, v in held.items()) + ".",
          "Practical rule (1, 3 and 4 hold and the ratio is .5 or more): "
          + ("**supported, as a candidate only (3 seeds)**." if all(held.values()) else "**not supported**."), "",
          "## Context: D-mid and E-mid against their start, seeds 0-2", ""]
    L += ctab([r for r in comp_rows if r["part"] == "context"])
    L += ["", "## Secondary measures (no predictions)", ""] + ctab([r for r in comp_rows if r["part"] == "secondary"])
    L += ["", "## Carry-over from the single-depth runs (NOT pre-registered)", "",
          "Mix seed s is paired with D-mid and E-mid seed s, the sets it was cut from. The rule is used as a guide "
          "only.", "", "### a. Signal groups per depth: observed against draws x the single arm's signal share", "",
          "| Depth | Seed | Draws in mix | N observed | N predicted | Observed / predicted |", "|---|---|---|---|---|---|"]
    for d, s, dr, ob, pr in co_sig:
        L.append(f"| {d} | {s} | {dr} | {ob} | {pr:.0f} | {ob / pr:.2f} |")
    for d in (2, 4):
        ratios = [ob / pr for dd, _, _, ob, pr in co_sig if dd == d]
        L.append(f"| {d} | mean | | | | {np.mean(ratios):.2f} |")
    L += ["", "### b. Linear additive model: gain = b2 N2 + b4 N4, b from the single arms", "",
          "Weights (mix N_K / single arm's N_K), per seed: "
          + ", ".join(f"s{s}: w2 {w2:.2f}, w4 {w4:.2f}" for s, (w2, w4) in weights.items()) + ".", "",
          "| Measure | Mix | Predicted | Mix - predicted | Noise | 2 se (mix) | Rule (guide) |", "|---|---|---|---|---|---|---|"]
    for m, mo, mp, j in lin_rows:
        L.append(f"| {m} | {mo:+.3f} | {mp:+.3f} | {j['diff']:+.3f} | {j['noise']:.3f} | {2 * j['se']:.3f} "
                 f"| {j['verdict']} |")
    L += ["", "### c. Dose-matched own depth: the single arm's M1r at the mix's count (signal groups or draws) of that depth", "",
          "| Depth | Matched on | Mix M1r | Single arm at the mix's count | Mix - matched | Noise | 2 se (mix) "
          "| Rule (guide) |", "|---|---|---|---|---|---|---|---|"]
    for d, how, mo, mp, j in dose_rows:
        L.append(f"| {d} | {how} | {mo:+.3f} | {mp:+.3f} | {j['diff']:+.3f} | {j['noise']:.3f} | {2 * j['se']:.3f} "
                 f"| {j['verdict']} |")
    L += ["", "### d. Gain per 1,000 same-depth signal groups (M1r_dK / N_K)", "",
          "| Depth | Mix | Single arm | Mix - single | Noise | 2 se | Rule (guide) |", "|---|---|---|---|---|---|---|"]
    for d, mo, mp, j in rate_rows:
        L.append(f"| {d} | {mo:.3f} | {mp:.3f} | {j['diff']:+.3f} | {j['noise']:.3f} | {2 * j['se']:.3f} "
                 f"| {j['verdict']} |")
    (out / "report.md").write_text("\n".join(L) + "\n")

    # ---- figure: change at test depths 2-5 ----
    fig_dir = Path(a.fig)
    fig_dir.mkdir(parents=True, exist_ok=True)
    prof = [("E2_d2", 2, "E2 d2 (450)"), ("P_d3", 3, "E2 d3 + D3 (3,450)"), ("P_d4", 4, "E2 d4 + D4 (3,450)"),
            ("M3", 5, "E2 d5 + D5 (1,950)")]
    with (fig_dir / "g2_depth_profile.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "test_depth", "measure", "test", "seeds", "change_by_seed", "mean_change", "sd",
                    "two_se_arm", "linear_prediction_mean"])
        for arm in STEMS:
            for m, d, t in prof:
                v = vals(arm, m)
                w.writerow([arm, d, m, t, "0-2", ";".join(f"{s}:{v[s]:.6g}" for s in G2_SEEDS),
                            f"{np.mean(list(v.values())):.6g}", f"{np.std(list(v.values()), ddof=1):.6g}",
                            f"{2 * se_of(m, [rs(arm)]):.6g}",
                            f"{np.mean(list(pred_lin[m].values())):.6g}" if arm == "mix" else ""])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.axhline(0, color="black", lw=0.8)
    off = {"d2H_mid": -0.18, "mix": 0.0, "d4H_mid": 0.18}
    for arm in ("d2H_mid", "mix", "d4H_mid"):
        xs, ms = [], []
        for m, d, _ in prof:
            v = list(vals(arm, m).values())
            x = d + off[arm]
            ax.scatter([x] * len(v), v, s=14, color=COLOR[arm], alpha=0.45, lw=0)
            ax.errorbar(x, np.mean(v), yerr=2 * se_of(m, [rs(arm)]), fmt="o", ms=7, color=COLOR[arm], capsize=3,
                        label=LABEL[arm] if m == "E2_d2" else None)
            xs.append(x)
            ms.append(np.mean(v))
        ax.plot(xs, ms, color=COLOR[arm], lw=1.2, alpha=0.8)
    ax.set_xticks([2, 3, 4, 5])
    ax.set_xticklabels(["2\nE2", "3\nE2+D3", "4\nE2+D4", "5\nE2+D5"])
    ax.set_xlabel("test depth")
    ax.set_ylabel("change in greedy accuracy, step 0 to 100")
    ax.set_title("Mixed set: change at each test depth (seeds 0-2)", fontsize=11)
    ax.legend(loc="upper right")
    fig.text(0.01, -0.10, "Big dots: mean of 3 seeds, bars ±2 se of the test. Small dots: single seeds. "
             "Depth 2: E2 only (450 problems).", fontsize=8, color="#555555")
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"g2_depth_profile.{ext}")
    print(f"wrote {out}/report.md, values.csv, comparisons.csv; {fig_dir}/g2_depth_profile.csv/.png/.pdf")


if __name__ == "__main__":
    main()
