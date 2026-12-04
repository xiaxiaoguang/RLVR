"""F1: inside one model that trains on depth 2 and depth 4 at once, is a depth-4 signal worth less than a depth-2
signal? A second test of claim 1 (the grid's Z1: .092 against .017 gain per 1,000 signal groups), read from the
8 runs of A against C.

    .venv/bin/python experiments/sampler-ac/analysis/f1_mixed_depth.py [--out figures/sampler-ac]
    .venv/bin/python experiments/sampler-ac/analysis/f1_plot.py           (draws the figures from the CSV files)

Reads (nothing is written into runs/):
  - the 8 runs rl-pt-tree-mix-cf0.0035-s0-ac_{A,C}_pool-G8-s{0..3} (rlvr.analysis.run_folders("ac")):
    rollouts.jsonl (every group of every step: step, depth, rewards, lens; the script stops unless each step 1..250
    has all 64 groups and the signal count of each step equals round(signal_frac x 64) of metrics.jsonl),
    eval_problems.jsonl (E2 at steps 0, 50, ..., 250; the cell tests every 25 steps), summary.json;
  - runs/tree-v1/eval_d34/ (D4 of the final checkpoints and of the base model; d34_analysis.dk_correct);
  - the 30 grid runs (grid_analysis.Run), for the reference rates of part 4 only. figures/depth-passrate-grid/
    z1_gain_vs_signal.csv gives the Z1 slopes; f1_plot.py reads them from there.

Definitions:
  signal group  a group of 8 answers whose rewards are not all equal (its advantages are not all 0)
  N2, N4        the number of signal groups on depth-2 / depth-4 problems in a range of steps
  E2            change of greedy accuracy on E2 at depth K (450 problems)
  M1r           change of the mean accuracy on the three cell tests of depth K (low, mid, high): Z1's measure
  E2+D4         (step 250 and depth 4 only; post-hoc) change on E2 depth 4 and D4 pooled (3,450 problems), as in
                d34_analysis.py; the base model's D4 is the step-0 value
  rate          1000 x gain at depth K / N_K (gain per 1,000 same-depth signal groups), per run; then mean over seeds

Parts and outputs (in --out):
  1. f1_windows.csv: per run and per 50-step window (and steps 1-250): groups drawn, N, mean answer length (tokens,
     mean over the 8 answers, then over groups) and mean reward of the signal groups, by depth; gains by depth.
  2. f1_rates.csv, f1_rates_rule.csv: the same-depth rates over steps 1-50, 1-100, 1-250 and (post-hoc) 101-250,
     and the rule for "better" on
     depth 2 against depth 4 inside each sampler: rlvr.analysis.judge_late with x = the depth-2 rate and y = the
     depth-4 rate of each seed (seeds 0-2, confirmed by seed 3). se = root mean square of the two rates' se, as
     grid_analysis.py does for two arms on different tests; a rate's se = sqrt(p (1 - p) / n) / mean N (M1r:
     sqrt(sum p_i (1 - p_i) / n_i) / 3), p = the sampler's mean accuracy at the range's last step.
  3. f1_cumulative_gain.csv (figure 1): gain from step 0 against the same-depth signal groups so far, every 25
     steps (M1r) and 50 steps (E2), per run.
  4. The confound. Inside a mixed run a depth-2 signal can move depth-4 accuracy and the reverse, so 'depth-4 gain /
     N4' is not the value of a depth-4 signal. Model, per test depth d: gain_d = b_d2 N2 + b_d4 N4 (b in gain per
     1,000 groups; additive; constant over time; for 4b also the same in mixed and pure batches).
     4a. f1_decomposition.csv: the four b fitted from the mixed runs alone, by least squares over windows (M1r: 10
         windows of 25 steps; E2: 5 of 50), once without and once with a free intercept per window. With the
         intercepts only the A-against-C difference inside a window is left as leverage. 95% intervals: 1,000
         bootstrap draws of runs (4 seeds with replacement within each sampler); they show seed noise only, not
         the error of a wrong model. The same b measured in the grid are printed beside them.
     4b. f1_sensitivity.csv (figure 2): at S = 100, the depth-4 rate implied by an assumed cross-effect x of
         depth-2 signals on depth-4 accuracy, b44(x) = (gain_4 - x N2) / N4, and the break-even x* at which b44
         equals the depth-2 rate gain_2 / N2 (claim 1 holds in the mixed runs exactly when x > x*). Compared with
         the grid's measured cross-effect: f1_grid_rates.csv (each grid arm's gain at each test depth per 1,000
         of its own signal groups, step 100, mean over 5 seeds).

Choices made after seeing data (the A-against-C report and the plan's results were read before this script):
  - Parts 4a and 4b were designed after seeing that A and C have the same depth mix of signals (N4/N2 about .30
    in both), which leaves A against C with almost no leverage on the confound.
  - S = 100 in part 4b and figure 2, because the grid ran 100 steps, so its rates exist only up to step 100.
  - M1r as the measure of figure 1, because it is Z1's measure and the cell tests exist every 25 steps. E2 (the
    plan's measure for A against C) is in every CSV and table.
  - The mean reward of the signal groups (part 1) was added to show that the two depths' signals do not come from
    the same pass rate.
  - The range 101-250 in part 2 was added after the window table showed depth 2 flat and depth 4 rising there.
  - E2+D4 (depth 4, step 250) is post-hoc, as D4 itself is (d34_analysis.py).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rlvr.analysis import BANDS, ROOT, arm_name, judge_late, load_tests, run_folders, summary
from rlvr.io import read_jsonl

sys.path.insert(0, str(ROOT / "experiments/depth-passrate-grid/analysis"))
from d34_analysis import dk_correct  # noqa: E402
from grid_analysis import Run as GridRun  # noqa: E402

DEPTHS = (2, 4)
MEASURES = ("E2", "M1r")
WINDOW = {"E2": 50, "M1r": 25}  # the test interval of each measure
RATE_RANGES = ((0, 50), (0, 100), (0, 250), (100, 250))  # (100, 250): post-hoc
SENS_STEP = 100
K = 1000.0
N_BOOT = 1000


def tests_of(measure: str, d: int) -> list[str]:
    return [f"E2:d{d}"] if measure == "E2" else [f"cell:d{d}H_{b}" for b in BANDS]


class MixRun:
    def __init__(self, folder: Path, tests: dict):
        s = summary(folder)
        self.arm, self.seed, self.name, self.last = arm_name(s["dataset"]), s["seed"], folder.name, s["steps"]
        G, P = s["group_size"], s["prompts_per_step"]
        rows = []
        for r in read_jsonl(folder / "rollouts.jsonl"):
            if len(r["rewards"]) != G or len(r["lens"]) != G:
                raise SystemExit(f"{folder.name}: a group without {G} rewards and lengths at step {r['step']}")
            rows.append((r["step"], r["depth"], len(set(r["rewards"])) > 1, float(np.mean(r["rewards"])),
                         float(np.mean(r["lens"]))))
        self.g = pd.DataFrame(rows, columns=["step", "depth", "signal", "reward", "len"])
        per = self.g.groupby("step").size()
        if list(per.index) != list(range(1, self.last + 1)) or (per != P).any():
            raise SystemExit(f"{folder.name}: rollouts.jsonl does not hold all {P} groups of steps 1..{self.last}")
        if set(self.g.depth) != set(DEPTHS):
            raise SystemExit(f"{folder.name}: depths {sorted(set(self.g.depth))}, expected {DEPTHS}")
        logged = {x["step"]: round(x["signal_frac"] * P) for x in read_jsonl(folder / "metrics.jsonl")}
        mine = self.g.groupby("step").signal.sum()
        bad = [st for st in mine.index if mine[st] != logged[st]]
        if bad:
            raise SystemExit(f"{folder.name}: signal count differs from metrics.jsonl at steps {bad[:5]}")
        self.correct = {(r["step"], r["eval_set"], r["pid"]): bool(r["correct"])
                        for r in read_jsonl(folder / "eval_problems.jsonl") if r["eval_set"] in ("E2", "cell")}
        self.tests = tests

    def acc(self, step: int, measure: str, d: int) -> float:
        return float(np.mean([np.mean([self.correct[(step, *k)] for k in self.tests[t]])
                              for t in tests_of(measure, d)]))

    def gain(self, s0: int, s1: int, measure: str, d: int) -> float:
        return self.acc(s1, measure, d) - self.acc(s0, measure, d)

    def groups(self, s0: int, s1: int, d: int) -> pd.DataFrame:
        """The groups of depth d in steps s0+1..s1."""
        g = self.g
        return g[(g.step > s0) & (g.step <= s1) & (g.depth == d)]

    def N(self, s0: int, s1: int, d: int) -> int:
        return int(self.groups(s0, s1, d).signal.sum())


def se_rate(runs: list[MixRun], measure: str, d: int, S: int, tests: dict, s0: int = 0) -> float:
    """se of a rate (per 1,000 groups): the test's sampling error at step S over the mean N of steps s0+1..S."""
    names = tests_of(measure, d)
    p = {t: np.mean([np.mean([r.correct[(S, *k)] for k in tests[t]]) for r in runs]) for t in names}
    se = np.sqrt(sum(p[t] * (1 - p[t]) / len(tests[t]) for t in names)) / len(names)
    return float(se / np.mean([r.N(s0, S, d) for r in runs]) * K)


def fit(df: pd.DataFrame, intercepts: bool) -> dict[str, float]:
    """Least squares of gain_d on N2, N4 (thousands), optionally with one free intercept per window."""
    X = df[["N2", "N4"]].to_numpy() / K
    if intercepts:
        X = np.hstack([X, pd.get_dummies(df.s0).to_numpy(float)])
    out = {}
    for d in DEPTHS:
        b = np.linalg.lstsq(X, df[f"g{d}"].to_numpy(), rcond=None)[0]
        out[f"b{d}2"], out[f"b{d}4"] = float(b[0]), float(b[1])
    return out


def grid_rates(tests: dict) -> pd.DataFrame:
    rows = []
    for f in run_folders("grid"):
        r = GridRun(f, tests)
        for measure in MEASURES:
            for d in DEPTHS:
                names = tests_of(measure, d)
                g = np.mean([r.acc(SENS_STEP, t) - r.acc(0, t) for t in names])
                rows.append({"arm": r.arm, "train_depth": int(r.arm[1]), "seed": r.seed, "measure": measure,
                             "test_depth": d, "step": SENS_STEP, "signals": r.signals[SENS_STEP],
                             "rate": g / r.signals[SENS_STEP] * K})
    df = pd.DataFrame(rows)
    assert df.groupby("arm").seed.nunique().eq(5).all() and df.arm.nunique() == 6, "expected 6 grid arms x 5 seeds"
    return (df.groupby(["arm", "train_depth", "measure", "test_depth", "step"])
            .agg(rate_per_1k=("rate", "mean"), sd=("rate", lambda v: v.std(ddof=1)), seeds=("rate", "size"))
            .reset_index())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "figures/sampler-ac"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    tests = load_tests()
    runs = [MixRun(f, tests) for f in run_folders("ac")]
    by = {a: sorted((r for r in runs if r.arm == a), key=lambda r: r.seed) for a in ("A", "C")}
    assert [r.seed for r in by["A"]] == [r.seed for r in by["C"]] == [0, 1, 2, 3], "expected seeds 0-3 of A and C"
    last = runs[0].last
    pd.set_option("display.width", 200)

    # 1. windows
    rows = []
    for r in runs:
        for s0, s1 in [(s, s + 50) for s in range(0, last, 50)] + [(0, last)]:
            for d in DEPTHS:
                g = r.groups(s0, s1, d)
                sg = g[g.signal]
                rows.append({"arm": r.arm, "seed": r.seed, "s0": s0, "s1": s1, "depth": d, "drawn": len(g),
                             "signals": len(sg), "len_signal": sg.len.mean(), "reward_signal": sg.reward.mean(),
                             "reward_all": g.reward.mean(), "gain_E2": r.gain(s0, s1, "E2", d),
                             "gain_M1r": r.gain(s0, s1, "M1r", d)})
    win = pd.DataFrame(rows)
    win.round(6).to_csv(out / "f1_windows.csv", index=False)
    tot = win[(win.s0 == 0) & (win.s1 == last)]
    print("## 1. Steps 1-250, mean over 4 seeds per sampler (signal groups, groups drawn, signal-group answer "
          "length and reward)")
    print(tot.groupby(["arm", "depth"])[["drawn", "signals", "len_signal", "reward_signal", "reward_all",
                                         "gain_E2", "gain_M1r"]].mean().round(3).to_string())
    print("signal groups of both depths, steps 1-250 (earlier report: A 4,610, C 6,543):",
          tot.groupby(["arm", "seed"]).signals.sum().groupby("arm").mean().to_dict())
    w = win[win.s1 - win.s0 == 50].pivot_table(index=["arm", "seed", "s0"], columns="depth",
                                                values=["signals", "gain_E2", "len_signal"])
    w[("mix_N4/N2", "")] = w[("signals", 4)] / w[("signals", 2)]
    print("\nper 50-step window, mean over seeds:")
    print(w.groupby(["arm", "s0"]).mean().round(3).to_string())

    # 2. same-depth rates and the rule
    rows, judged = [], []
    for a, rs in by.items():
        for s0, S in RATE_RANGES:
            for measure in MEASURES:
                rate = {d: {r.seed: r.gain(s0, S, measure, d) / r.N(s0, S, d) * K for r in rs} for d in DEPTHS}
                for r in rs:
                    for d in DEPTHS:
                        rows.append({"arm": a, "seed": r.seed, "from_step": s0, "step": S, "measure": measure,
                                     "depth": d, "signals": r.N(s0, S, d), "gain": r.gain(s0, S, measure, d),
                                     "rate_per_1k": rate[d][r.seed]})
                se = float(np.sqrt((se_rate(rs, measure, 2, S, tests, s0) ** 2
                                    + se_rate(rs, measure, 4, S, tests, s0) ** 2) / 2))
                j = judge_late(rate[2], rate[4], se)
                judged.append({"arm": a, "from_step": s0, "step": S, "measure_d2": measure, "measure_d4": measure,
                               "rate_d2": np.mean(list(rate[2].values())), "rate_d4": np.mean(list(rate[4].values())),
                               "diff": j["diff"], "noise": j["noise"], "2se": 2 * se, "all_seeds": j["all_seeds"],
                               "verdict": j["verdict"]})
        # post-hoc: depth 4 on E2+D4 at the last step against depth 2 on E2
        base4 = dk_correct(ROOT / "runs/tree-v1/eval_d34/base", 4)
        rate4, rate2, p_end = {}, {}, []
        for r in rs:
            end4 = dk_correct(ROOT / f"runs/tree-v1/eval_d34/{r.name}", 4)
            assert set(end4) == set(base4) and len(base4) == 3000, r.name
            e2 = [k for k in tests["E2:d4"]]
            start = [r.correct[(0, *k)] for k in e2] + [base4[p] for p in base4]
            now = [r.correct[(last, *k)] for k in e2] + [end4[p] for p in base4]
            g4 = float(np.mean(now) - np.mean(start))
            p_end.append(float(np.mean(now)))
            rate4[r.seed] = g4 / r.N(0, last, 4) * K
            rate2[r.seed] = r.gain(0, last, "E2", 2) / r.N(0, last, 2) * K
            rows.append({"arm": a, "seed": r.seed, "from_step": 0, "step": last, "measure": "E2+D4 (post-hoc)",
                         "depth": 4,
                         "signals": r.N(0, last, 4), "gain": g4, "rate_per_1k": rate4[r.seed]})
        p = float(np.mean(p_end))
        se4 = np.sqrt(p * (1 - p) / 3450) / np.mean([r.N(0, last, 4) for r in rs]) * K
        se = float(np.sqrt((se_rate(rs, "E2", 2, last, tests) ** 2 + se4 ** 2) / 2))
        j = judge_late(rate2, rate4, se)
        judged.append({"arm": a, "from_step": 0, "step": last, "measure_d2": "E2", "measure_d4": "E2+D4 (post-hoc)",
                       "rate_d2": np.mean(list(rate2.values())), "rate_d4": np.mean(list(rate4.values())),
                       "diff": j["diff"], "noise": j["noise"], "2se": 2 * se, "all_seeds": j["all_seeds"],
                       "verdict": j["verdict"]})
    pd.DataFrame(rows).round(6).to_csv(out / "f1_rates.csv", index=False)
    jt = pd.DataFrame(judged)
    jt.round(6).to_csv(out / "f1_rates_rule.csv", index=False)
    print("\n## 2. Gain per 1,000 same-depth signal groups (mean of 4 seeds), depth 2 against depth 4, the rule")
    print(jt.round(4).to_string(index=False))

    # 3. cumulative curves (figure 1)
    rows = []
    for r in runs:
        for measure in MEASURES:
            for S in range(0, last + 1, WINDOW[measure]):
                for d in DEPTHS:
                    rows.append({"arm": r.arm, "seed": r.seed, "measure": measure, "depth": d, "step": S,
                                 "signals_same": r.N(0, S, d), "signals_other": r.N(0, S, 6 - d),
                                 "change": r.gain(0, S, measure, d)})
    pd.DataFrame(rows).round(6).to_csv(out / "f1_cumulative_gain.csv", index=False)

    # 4a. decomposition from the mixed runs alone
    grid = grid_rates(tests)
    grid.round(6).to_csv(out / "f1_grid_rates.csv", index=False)

    def grid_b(measure, train, test):
        g = grid[(grid.measure == measure) & (grid.train_depth == train) & (grid.test_depth == test)].rate_per_1k
        return float(g.min()), float(g.max())

    rng = np.random.default_rng(0)
    rows = []
    print("\n## 4a. gain_d = b_d2 N2 + b_d4 N4, fitted over windows of the 8 mixed runs (per 1,000 groups); "
          "95% bootstrap over runs; grid range = min-max over the 3 grid arms of the training depth, step 100")
    for measure in MEASURES:
        W = WINDOW[measure]
        df = pd.DataFrame([{"arm": r.arm, "seed": r.seed, "s0": s0, "N2": r.N(s0, s0 + W, 2),
                            "N4": r.N(s0, s0 + W, 4), "g2": r.gain(s0, s0 + W, measure, 2),
                            "g4": r.gain(s0, s0 + W, measure, 4)} for r in runs for s0 in range(0, last, W)])
        corr = float(np.corrcoef(df.N2, df.N4)[0, 1])
        for intercepts in (False, True):
            est = fit(df, intercepts)
            boot = []
            for _ in range(N_BOOT):
                pick = [(a, s) for a in by for s in rng.choice(4, 4)]
                boot.append(fit(pd.concat([df[(df.arm == a) & (df.seed == s)] for a, s in pick]), intercepts))
            boot = pd.DataFrame(boot)
            for c, v in est.items():
                lo, hi = grid_b(measure, int(c[2]), int(c[1]))
                rows.append({"measure": measure, "window_steps": W, "intercept_per_window": intercepts,
                             "coef": c, "estimate": v, "lo95": boot[c].quantile(.025), "hi95": boot[c].quantile(.975),
                             "grid_min": lo, "grid_max": hi, "corr_N2_N4": corr})
    dec = pd.DataFrame(rows)
    dec.round(6).to_csv(out / "f1_decomposition.csv", index=False)
    print(dec.round(3).to_string(index=False))

    # 4b. sensitivity to the cross-effect (figure 2)
    rows = []
    for measure in MEASURES:
        lo, hi = grid_b(measure, 2, 4)
        own4 = grid_b(measure, 4, 4)
        for a, rs in by.items():
            N2 = np.mean([r.N(0, SENS_STEP, 2) for r in rs]) / K
            N4 = np.mean([r.N(0, SENS_STEP, 4) for r in rs]) / K
            g2 = np.mean([r.gain(0, SENS_STEP, measure, 2) for r in rs])
            g4 = np.mean([r.gain(0, SENS_STEP, measure, 4) for r in rs])
            b22 = g2 / N2
            rows.append({"measure": measure, "arm": a, "step": SENS_STEP, "seeds": len(rs), "N2_k": N2, "N4_k": N4,
                         "gain_d2": g2, "gain_d4": g4, "rate_d2": b22, "naive_rate_d4": g4 / N4,
                         "breakeven_x": (g4 - b22 * N4) / N2, "grid_cross_min": lo, "grid_cross_max": hi,
                         "implied_d4_at_grid_min": (g4 - lo * N2) / N4, "implied_d4_at_grid_max": (g4 - hi * N2) / N4,
                         "grid_own_d4_min": own4[0], "grid_own_d4_max": own4[1]})
    sens = pd.DataFrame(rows)
    sens.round(6).to_csv(out / "f1_sensitivity.csv", index=False)
    print(f"\n## 4b. Step 0 to {SENS_STEP}: implied depth-4 rate b44(x) = (gain_4 - x N2) / N4 (seed means; "
          "rates per 1,000 groups)")
    print(sens.round(4).T.to_string())
    print(f"\nwrote f1_windows.csv, f1_rates.csv, f1_rates_rule.csv, f1_cumulative_gain.csv, f1_decomposition.csv, "
          f"f1_grid_rates.csv, f1_sensitivity.csv in {out}")


if __name__ == "__main__":
    main()
