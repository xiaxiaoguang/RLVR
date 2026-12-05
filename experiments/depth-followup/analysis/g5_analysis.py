"""G5 of README.md beside analysis/: new seeds 5, 6 and 7 of D-mid and E-mid, judged as a planned test of claim 2.

    .venv/bin/python experiments/depth-followup/analysis/g5_analysis.py --out <new folder> [--fig figures/depth-followup]

Runs read (runs/tree-v1/rl-pt-tree-mix-cf0.0035-s0-<stem>-G8-s<seed>, no tag):
  new   fu_d2H_mid_s{5,6,7} (arm d2H_mid = D-mid), fu_d4H_mid_s{5,6,7} (arm d4H_mid = E-mid)
  grid  grid_d2H_mid_s{0-4}, grid_d4H_mid_s{0-4}: the sign of the earlier result, the reproduction check, the
        8-seed means
  D3/D4 of each final checkpoint from runs/tree-v1/eval_d34/<run name>/steps.parquet; step 0 from .../base/.

Measures (change from step 0 to step 100; README.md § What all four share), with the grid's code where it can be
imported (experiments/depth-passrate-grid/analysis/):
  P_d3, P_d4  greedy accuracy on E2 depth K + DK pooled (3,450 problems); d34_analysis.dk_correct for DK, the
              pooling as in d34_analysis.main. se = sqrt(p (1 - p) / 3,450), p = mean accuracy at step 100 of the
              arms compared.
  M3          greedy accuracy on E2 depth 5 + D5 pooled (1,950) for BOTH arms (the README's table defines M3 so;
              grid_analysis.py's M3 for depth-2 arms is E2 depth 3, so it is not used for D-mid here).
              grid_analysis.Run.acc; se = sqrt(p (1 - p) / 1,950), p = the arm's mean accuracy at step 100.
  S5          mean number of leading correct step lines (n_correct of eval_problems.jsonl) on E2 depth 5 + D5, as
              z5_step_score.py; se = sd / sqrt(1,950), sd = the per-problem sd (ddof 1) at step 100 in each run,
              root mean square over the arm's seeds.
  M1, M5      grid_analysis.Run.value and se_of: own cell test; M5 = M1 / signal groups of steps 1-100. D-mid
              against E-mid use different tests, so se = root mean square of the two arms' se, and M5 divides it by
              the mean signal count of both arms (as grid_analysis.py).
The rule: rlvr.analysis.judge. Seeds 5, 6, 7 are mapped to positions 0, 1, 2 (followup_analysis.py header), so
judge's verdict is "candidate" when the pass test holds (|diff| > 2 noise and > 2 se) and there are no confirming
seeds. "confirmed" = pass with the sign of the grid's 5-seed mean difference; "not confirmed" otherwise. The grid's
5-seed comparison is recomputed here with judge on seeds 0-4 (its sign, and the reproduction check).

Comparisons (README.md § G5): 1 E-mid against start on P_d4; 2 D-mid against start on P_d4; 3 E-mid against D-mid on
P_d4; 4 each arm against start on M3 and on S5; 5 D-mid against E-mid on M5. P_d3 and M1 are reported as values
only (mean, sd, 2 se); the README gives them no comparison, so no verdict. Also the mean of each arm over seeds 0-7.

Choices not fixed by the README (all made before seeing the G5 numbers, while writing this script):
  - se of each new-seed comparison uses the step-100 accuracies (or sd) of the new seeds only.
  - M3 of D-mid is E2d5+D5 (above). Checked against the README's grid value −.011 before trusting it.
  - The step-0 greedy answers are read from each run; the script counts problems whose step-0 correctness differs
    from the first grid run (reported) instead of assuming they are equal.
  - Figure: three panels (P_d4, M3, S5), one row per arm, hollow dots for grid seeds 0-4 and filled dots for new
    seeds 5-7, a tick for each group's mean, a line at 0, and a bar of ±2 se around the new-seed mean.

Outputs in --out: report.md, values.csv (one row per run and measure), comparisons.csv. With --fig <folder>: the
figure g5_replication.png, .pdf and its data g5_replication.csv (the rows of values.csv drawn, with the means and se).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT_ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT_))
sys.path.insert(0, str(ROOT_ / "experiments/depth-passrate-grid/analysis"))

import numpy as np  # noqa: E402

from d34_analysis import dk_correct  # noqa: E402
from grid_analysis import Run, se_of  # noqa: E402
from rlvr.analysis import ARM_COLOR, MODEL, ROOT, RUNS, judge, load_tests, plot_style  # noqa: E402
from rlvr.io import read_jsonl  # noqa: E402

ARMS = ("d2H_mid", "d4H_mid")
LABEL = {"d2H_mid": "D-mid (depth 2)", "d4H_mid": "E-mid (depth 4)"}
NEW, GRID = (5, 6, 7), (0, 1, 2, 3, 4)
REMAP = {5: 0, 6: 1, 7: 2}
N_POOL = {3: 3450, 4: 3450}
N5 = 1950
MEASURES = ("P_d4", "P_d3", "M3", "S5", "M1", "M5")


def load_runs():
    """arm -> seed -> dict of measure -> (change, value at step 100), plus extras."""
    tests = load_tests()
    depth = {r["pid"]: r["depth"] for r in read_jsonl(ROOT / "data/tree-v1/eval/v1/E2.jsonl")}
    ev = RUNS / "eval_d34"
    base = {d: dk_correct(ev / "base", d) for d in (3, 4)}
    pat = re.compile(rf"^rl-{MODEL}-(grid|fu)_(d[24]H_mid)_s(\d+)-G8-s(\d+)$")
    out: dict[str, dict[int, dict]] = {}
    step0_ref, step0_diff = None, {}
    for f in sorted(RUNS.iterdir()):
        m = pat.match(f.name)
        if not m or not (f / "summary.json").exists():
            continue
        kind, arm, set_seed, seed = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        s = json.loads((f / "summary.json").read_text())
        assert s["seed"] == seed == set_seed and s["steps"] == 100 and s["dataset"] == f"{kind}_{arm}_s{seed}", f
        assert (kind == "fu") == (seed in NEW), f
        r = Run(f, tests)
        r.arm = arm  # Run derives "fu_d4H_mid" from the dataset name; the measures need the bare arm
        rows = [x for x in read_jsonl(f / "eval_problems.jsonl") if x["step"] in (0, 100)]
        e2 = {(x["step"], x["pid"]): bool(x["correct"]) for x in rows if x["eval_set"] == "E2"}
        nc = {(x["step"], x["eval_set"], x["pid"]): x["n_correct"] for x in rows}
        v: dict[str, tuple[float, float]] = {}
        for d in (3, 4):  # as d34_analysis.main
            pids = [p for (st, p) in e2 if st == 0 and depth[p] == d]
            end = dk_correct(ev / f.name, d)
            assert len(pids) == 450 and len(end) == len(base[d]) == 3000 and set(end) == set(base[d]), (f, d)
            start = [e2[(0, p)] for p in pids] + [base[d][p] for p in base[d]]
            now = [e2[(100, p)] for p in pids] + [end[p] for p in base[d]]
            v[f"P_d{d}"] = (float(np.mean(now) - np.mean(start)), float(np.mean(now)))
        v["M3"] = (r.acc(100, "E2d5+D5") - r.acc(0, "E2d5+D5"), r.acc(100, "E2d5+D5"))
        s0 = np.array([nc[(0, *k)] for k in tests["E2d5+D5"]], float)
        s1 = np.array([nc[(100, *k)] for k in tests["E2d5+D5"]], float)
        v["S5"] = (float(s1.mean() - s0.mean()), float(s1.mean()))
        for k in ("M1", "M5"):
            v[k] = r.value(k, 100)
        # step-0 greedy answers: same base model, so they should agree across runs
        z = {k: c for k, c in r.correct.items() if k[0] == 0}
        if step0_ref is None:
            step0_ref = z
        step0_diff[f.name] = sum(z[k] != step0_ref[k] for k in step0_ref)
        out.setdefault(arm, {})[seed] = {"v": v, "run": r, "s5_var": float(s1.var(ddof=1)), "kind": kind,
                                         "name": f.name, "signals": r.signals[100]}
    for a in ARMS:
        assert sorted(out[a]) == sorted(GRID + NEW), (a, sorted(out.get(a, {})))
    return out, tests, step0_diff


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", default=None)
    args = ap.parse_args()
    runs, tests, step0_diff = load_runs()

    def vals(a, m, seeds, remap=False):
        return {(REMAP[s] if remap else s): runs[a][s]["v"][m][0] for s in seeds}

    def end(a, m, seeds):
        return float(np.mean([runs[a][s]["v"][m][1] for s in seeds]))

    def se(m, arms, seeds):
        """Sampling error of the measure for a comparison of `arms` (one arm: against its start)."""
        if m in ("P_d3", "P_d4", "M3"):
            p = float(np.mean([end(a, m, seeds) for a in arms]))
            return float(np.sqrt(p * (1 - p) / (N_POOL[int(m[-1])] if m.startswith("P") else N5)))
        if m == "S5":
            assert len(arms) == 1
            return float(np.sqrt(np.mean([runs[arms[0]][s]["s5_var"] for s in seeds])) / np.sqrt(N5))
        # M1, M5 as grid_analysis.py: per-arm se on its own cell test, root mean square over the arms
        sig = float(np.mean([runs[a][s]["signals"] for a in arms for s in seeds]))
        per = []
        for a in arms:
            p = {t: float(np.mean([runs[a][s]["run"].acc(100, t) for s in seeds])) for t in (f"cell:{a}",)}
            per.append(se_of(m, a, p, tests, sig))
        return float(np.sqrt(np.mean(np.square(per))))

    # (no, x, y or None = start, measure, grid sign source)
    comps = [(1, "d4H_mid", None, "P_d4"), (2, "d2H_mid", None, "P_d4"), (3, "d4H_mid", "d2H_mid", "P_d4"),
             (4, "d4H_mid", None, "M3"), (4, "d2H_mid", None, "M3"), (4, "d4H_mid", None, "S5"),
             (4, "d2H_mid", None, "S5"), (5, "d2H_mid", "d4H_mid", "M5")]
    crow, L_comp = [], []
    for no, x, y, m in comps:
        arms = [x] if y is None else [x, y]
        g = judge(vals(x, m, GRID), 0.0 if y is None else vals(y, m, GRID), se(m, arms, GRID))
        n = judge(vals(x, m, NEW, True), 0.0 if y is None else vals(y, m, NEW, True), se(m, arms, NEW))
        passed = n["verdict"] == "candidate"
        assert n["verdict"] in ("candidate", "no difference (seeds 0-2)"), n
        same = np.sign(n["diff"]) == np.sign(g["diff"])
        verdict = "confirmed" if passed and same else "not confirmed"
        mx = float(np.mean(list(vals(x, m, NEW).values())))
        my = 0.0 if y is None else float(np.mean(list(vals(y, m, NEW).values())))
        crow.append([no, x, y or "start", m, len(NEW), f"{mx:.6g}", f"{my:.6g}", f"{n['diff']:.6g}",
                     f"{n['noise']:.6g}", f"{n['se']:.6g}", "pass" if passed else "no", f"{g['diff']:.6g}",
                     f"{g['noise']:.6g}", f"{g['se']:.6g}", g["verdict"], verdict])
        k = 1e5 if m == "M5" else 1
        L_comp.append(f"| {no} | {LABEL[x]} | {'start' if y is None else LABEL[y]} | {m} | {mx * k:+.3f} | "
                      f"{my * k:+.3f} | {n['diff'] * k:+.3f} | {n['noise'] * k:.3f} | {2 * n['se'] * k:.3f} | "
                      f"{'pass' if passed else 'no'} | {g['diff'] * k:+.3f} ({g['verdict']}) | **{verdict}** |")

    o = Path(args.out)
    o.mkdir(parents=True, exist_ok=False)
    with (o / "comparisons.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["no", "x", "y", "measure", "seeds_new", "mean_x_new", "mean_y_new", "diff_new", "noise_new",
                    "se_new", "pass_new", "diff_grid", "noise_grid", "se_grid", "verdict_grid", "verdict_g5"])
        w.writerows(crow)
    with (o / "values.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "seed", "source", "run", "measure", "change", "value_at_100", "signals_1_100"])
        for a in ARMS:
            for s in sorted(runs[a]):
                R = runs[a][s]
                for m in MEASURES:
                    w.writerow([a, s, R["kind"], R["name"], m, f"{R['v'][m][0]:.6g}", f"{R['v'][m][1]:.6g}",
                                R["signals"]])

    def cell(a, m, seeds):
        x = list(vals(a, m, seeds).values())
        k = 1e5 if m == "M5" else 1
        return f"{np.mean(x) * k:+.3f} ({np.std(x, ddof=1) * k:.3f}, {len(x)})"

    L = ["# G5: new seeds 5-7 of D-mid and E-mid", "",
         "Measures, rule and choices: the header of `experiments/depth-followup/analysis/g5_analysis.py`. "
         "Pre-registration: `experiments/depth-followup/README.md` § G5. M5 is shown times 10^5.", "",
         "## Pre-registered comparisons (seeds 5-7)", "",
         "Pass = |diff| > 2 noise and > 2 se on the three new seeds. Confirmed = pass with the sign of the grid's "
         "5-seed result (recomputed here, last-but-one column).", "",
         "| No. | X | Y | Measure | Mean X | Mean Y | X - Y | Noise | 2 se | Pass | Grid X - Y, 5 seeds (verdict) "
         "| G5 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"] + L_comp
    L += ["", "## Values: change from step 0 to step 100, mean (sd, seeds)", "",
          "| Arm | Seeds | " + " | ".join(MEASURES) + " |", "|---|---|" + "---|" * len(MEASURES)]
    for a in ARMS:
        for lab, seeds in (("5-7 (new)", NEW), ("0-4 (grid)", GRID), ("0-7 (all 8)", GRID + NEW)):
            L.append(f"| {LABEL[a]} | {lab} | " + " | ".join(cell(a, m, seeds) for m in MEASURES) + " |")
    L += ["", "P_d3 and M1 have no pre-registered comparison in G5; their 2 se on seeds 5-7 (each arm against its "
          "start, as a scale only, no verdict): " + "; ".join(
              f"{LABEL[a]} {m} {2 * se(m, [a], NEW):.3f}"
              for a in ARMS for m in ("P_d3", "M1")) + ".", ""]
    L += ["## Signal groups (steps 1-100), mean (sd, seeds)", "", "| Arm | 5-7 | 0-4 |", "|---|---|---|"]
    for a in ARMS:
        L.append(f"| {LABEL[a]} | " + " | ".join(
            f"{np.mean([runs[a][s]['signals'] for s in ss]):.0f} ({np.std([runs[a][s]['signals'] for s in ss], ddof=1):.0f}, {len(ss)})"
            for ss in (NEW, GRID)) + " |")
    L += ["", "## Step-0 check", "",
          "Problems (all tests) whose step-0 greedy correctness differs from the first run read: "
          + ", ".join(f"{k.split('-s0-')[1]}: {v}" for k, v in step0_diff.items()) + "."]
    (o / "report.md").write_text("\n".join(L) + "\n")
    print(f"wrote {o}/report.md, values.csv, comparisons.csv")

    if args.fig:
        figure(Path(args.fig), runs, vals, se)


def figure(fd: Path, runs, vals, se):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd.mkdir(parents=True, exist_ok=True)
    panels = [("P_d4", "P_d4: accuracy, depth 4\n(E2 d4 + D4, 3,450 problems)"),
              ("M3", "M3: accuracy, depth 5\n(E2 d5 + D5, 1,950 problems)"),
              ("S5", "S5: step score, depth 5\n(leading correct lines)")]
    rows = []
    plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for ax, (m, title) in zip(axes, panels):
        for i, a in enumerate(ARMS):
            c = ARM_COLOR[a]
            for seeds, off, filled, lab in ((GRID, 0.17, False, "grid seeds 0-4"), (NEW, -0.17, True, "new seeds 5-7")):
                x = vals(a, m, seeds)
                ys = i + off + np.linspace(-0.05, 0.05, len(x))
                ax.scatter(list(x.values()), ys, s=36, facecolors=c if filled else "none", edgecolors=c,
                           linewidths=1.5, zorder=3)
                mu = float(np.mean(list(x.values())))
                ax.plot([mu, mu], [i + off - 0.12, i + off + 0.12], color="black", lw=2, zorder=4)
                s2 = 2 * se(m, [a], seeds)
                if filled:
                    ax.errorbar(mu, i + off, xerr=s2, color="black", lw=1, capsize=3, zorder=2)
                rows.append([m, a, lab, ";".join(f"{s}:{v:.6g}" for s, v in sorted(x.items())), f"{mu:.6g}",
                             f"{s2:.6g}"])
        ax.axvline(0, color="gray", lw=1)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("change, step 0 to 100")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks([0, 1], [LABEL[a] for a in ARMS])
    axes[0].set_ylim(-0.5, 1.5)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", mfc="none", mec="gray", label="grid seeds 0-4 (post hoc)"),
         Line2D([], [], marker="o", ls="", mfc="gray", mec="gray", label="new seeds 5-7 (planned test)"),
         Line2D([], [], color="black", lw=2, label="mean; bar = ±2 se of the new seeds")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.17))
    fig.suptitle("G5: change at depths 4 and 5, grid seeds 0-4 and new seeds 5-7", fontsize=11, y=1.03)
    fig.savefig(fd / "g5_replication.png")
    fig.savefig(fd / "g5_replication.pdf")
    with (fd / "g5_replication.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["measure", "arm", "seeds", "change_by_seed", "mean_change", "two_se"])
        w.writerows(rows)
    print(f"wrote {fd}/g5_replication.png, .pdf, .csv")


if __name__ == "__main__":
    main()
