"""Figure F2: gain against the running total of signal groups, from the cell test run every 25 steps.

    .venv/bin/python experiments/depth-passrate-grid/analysis/f2_gain_curves.py [--out figures/depth-passrate-grid]
    .venv/bin/python experiments/depth-passrate-grid/analysis/f2_gain_curves.py --plot-only   # redraw from the CSVs

Question: Z1 shows end points only (gain per signal group lower at depth 4 than at depth 2). Learning slows during a
run, so an arm with more signal groups can show a smaller gain per group for that reason alone. Is depth 2 already
ahead of depth 4 at an equal running total of signal groups?

Reads the 30 grid runs (rlvr.analysis.run_folders("grid")) through grid_analysis.Run (imported, not copied):
eval_problems.jsonl holds the greedy result of every cell-test problem at steps 0, 25, 50, 75, 100
(rl.probe_set = cell). metrics.jsonl gives the signal groups of each step, counted as in Z1:
round(signal_frac x prompts_per_step); the script checks that its running totals at steps 50 and 100 equal Run's.

Measures, per run and probe step S (change from step 0 to S of greedy accuracy):
  M1r     mean of the three cell-test accuracies of the arm's depth (Z1's measure)
  M1r_n   M1r / (1 - the step-0 M1r): the share of the room gained. Step-0 M1r is .603 at depth 2, .668 at depth 4
  M1      the arm's own cell test;  M1_n = M1 / (1 - its step-0 accuracy) (nan where the start is 1.00)

Tests of depth 2 against depth 4 (the project's rule for "better", rlvr.analysis.judge: |diff| > 2 x pooled seed
noise and > 2 x test sampling error on seeds 0-2, then seeds 3-4 the same sign):
  (a) first25  gain per signal group over steps 0-25 (gain at 25 / signal groups in steps 1-25)
  (b) at_T     gain at a common running total T, linear interpolation between the two probe steps around T (each
               cell test's accuracy is interpolated, then averaged). T runs over multiples of 250 that every run of
               the comparison reaches by step 100; the headline T is the largest of them.
  Comparisons: d2H_mid vs d4H_mid (planned pair; M1r, M1r_n, M1, M1_n), d2H_low vs d4H_low and d2H_high vs d4H_high
  (M1r, M1r_n), and the depth rows (M1r, M1r_n), where a depth row's value for seed s is the mean over its three
  bands of the runs with seed s (5 values per depth, so the rule's seed structure is kept).
  se: as grid_analysis.se_of at the compared point (the arm's mean accuracies over its runs); the two depths use
  different tests, so se = root mean square of the two arms' se (as grid_analysis does for M1). Per-signal values
  divide se by the arm's mean signal count; room-normalized values divide it by the room.
Bend of the curves: gain per signal group in each 25-step interval (delta gain / delta signal groups), per run.

Choices made after seeing data:
  - The T grid (multiples of 250, headline = the largest common) was set after seeing the running signal totals
    (not the gains): every grid run passes 993 groups by step 100, so the pooled rows can only go to T = 750.
  - The low and high band pairs were added to the brief's two comparisons (mid pair, pooled rows) after seeing that
    d2H_mid and d4H_mid have almost the same signal total at step 25 (about 1,360 and 1,460).
  - The headline measure is M1r (raw), as in Z1; M1r_n is reported beside it (the rooms differ by 1.2x only).

Outputs in --out: f2_gain_curves.csv (one row per run and probe step), f2_interval_slopes.csv (one row per run and
25-step interval), f2_equal_signal_tests.csv (one row per comparison, form, T and measure), and the figures
f2_gain_curves.png/.pdf (from the first CSV) and f2_interval_slopes.png/.pdf (from the second).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from rlvr.analysis import (BANDS, DEPTH_COLOR, depth_of, judge, load_tests, plot_style, run_folders,  # noqa: E402
                           summary)
from rlvr.config import ROOT  # noqa: E402
from rlvr.io import read_jsonl  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid_analysis import STEPS, Run, measure_tests, se_of  # noqa: E402

PROBES = (0, 25, 50, 75, 100)
BAND_LS = {"low": ":", "mid": "-", "high": "--"}
PAIRS = {"mid": (["d2H_mid"], ["d4H_mid"], ("M1r", "M1r_n", "M1", "M1_n")),
         "low": (["d2H_low"], ["d4H_low"], ("M1r", "M1r_n")),
         "high": (["d2H_high"], ["d4H_high"], ("M1r", "M1r_n")),
         "rows": ([f"d2H_{b}" for b in BANDS], [f"d4H_{b}" for b in BANDS], ("M1r", "M1r_n"))}


def running_signals(r: Run) -> dict[int, int]:
    """Probe step -> signal groups in steps 1..S, counted as Run counts them (checked against Run at 50 and 100)."""
    ppstep = summary(r.folder)["prompts_per_step"]
    m = read_jsonl(r.folder / "metrics.jsonl")
    assert sorted(x["step"] for x in m) == list(range(1, 101)), f"{r.folder}: metrics steps are not 1..100"
    out = {S: sum(round(x["signal_frac"] * ppstep) for x in m if x["step"] <= S) for S in PROBES}
    for S in STEPS:
        assert out[S] == r.signals[S], f"{r.folder}: signals at {S}: {out[S]} != Run's {r.signals[S]}"
    return out


def tests_of(arm: str, measure: str) -> list[str]:
    return measure_tests(arm)[measure.removesuffix("_n")]


def accs_at(r: Run, sig: dict[int, int], names: list[str], T: float) -> dict[str, float]:
    """Accuracy of each test at running total T of signal groups (linear between the probe steps around T)."""
    xs = [sig[S] for S in PROBES]
    if not xs[0] <= T <= xs[-1]:
        raise ValueError(f"{r.folder.name} does not reach T = {T} (max {xs[-1]})")
    return {t: float(np.interp(T, xs, [r.acc(S, t) for S in PROBES])) for t in names}


def gain(accs: dict[str, float], start: dict[str, float], measure: str) -> float:
    g = np.mean(list(accs.values())) - np.mean(list(start.values()))
    room = 1 - np.mean(list(start.values()))
    if measure.endswith("_n"):
        return g / room if room > 0 else float("nan")
    return float(g)


def compute(out: Path) -> None:
    tests = load_tests()
    runs = [Run(f, tests) for f in run_folders("grid")]
    assert len(runs) == 30, f"expected 30 grid runs, found {len(runs)}"
    sig = {id(r): running_signals(r) for r in runs}

    # 1. Curves: one row per run and probe step.
    rows = []
    for r in runs:
        s = sig[id(r)]
        row0 = {"arm": r.arm, "depth": depth_of(r.arm), "band": r.arm.split("_")[1], "seed": r.seed}
        for S in PROBES:
            row = dict(row0, step=S, signals=s[S])
            for m in ("M1r", "M1r_n", "M1", "M1_n"):
                names = tests_of(r.arm, m)
                row[m] = round(gain({t: r.acc(S, t) for t in names}, {t: r.acc(0, t) for t in names}, m), 6)
            rows.append(row)
    curves = pd.DataFrame(rows).sort_values(["depth", "band", "seed", "step"]).reset_index(drop=True)
    curves.to_csv(out / "f2_gain_curves.csv", index=False)

    # 2. Bend: gain per signal group in each 25-step interval.
    sl = []
    for (arm, seed), g in curves.groupby(["arm", "seed"]):
        g = g.set_index("step")
        for a, b in zip(PROBES[:-1], PROBES[1:]):
            ds = g.signals[b] - g.signals[a]
            sl.append({"arm": arm, "depth": depth_of(arm), "band": arm.split("_")[1], "seed": seed,
                       "interval": f"{a}-{b}", "signals_mid": (g.signals[a] + g.signals[b]) / 2, "d_signals": ds,
                       "M1r_per_1k": round(1000 * (g.M1r[b] - g.M1r[a]) / ds, 6),
                       "M1r_n_per_1k": round(1000 * (g.M1r_n[b] - g.M1r_n[a]) / ds, 6)})
    pd.DataFrame(sl).sort_values(["depth", "band", "seed", "interval"]).to_csv(out / "f2_interval_slopes.csv",
                                                                              index=False)

    # 3. Tests at equal running signal total.
    by_arm: dict[str, dict[int, Run]] = {}
    for r in runs:
        by_arm.setdefault(r.arm, {})[r.seed] = r

    def side(arms: list[str], m: str, form: str, T: float | None):
        """seed -> value (mean over the arms for that seed), and the se of that value."""
        names = tests_of(arms[0], m)
        assert all(tests_of(a, m) == names for a in arms) or len(arms) == 1
        per_seed: dict[int, list[float]] = {}
        accs, sigs = [], []
        for a in arms:
            for seed, r in by_arm[a].items():
                s = sig[id(r)]
                start = {t: r.acc(0, t) for t in names}
                if form == "first25":
                    acc = {t: r.acc(25, t) for t in names}
                    v = gain(acc, start, m) / s[25]
                    sigs.append(s[25])
                else:
                    acc = accs_at(r, s, names, T)
                    v = gain(acc, start, m)
                    sigs.append(1.0)
                per_seed.setdefault(seed, []).append(v)
                accs.append(acc)
        p = {t: float(np.mean([a[t] for a in accs])) for t in names}
        room = 1 - float(np.mean([by_arm[arms[0]][0].acc(0, t) for t in names]))
        se = se_of(m.removesuffix("_n"), arms[0], p, tests, 1.0) / float(np.mean(sigs))
        if m.endswith("_n"):
            se = se / room
        return {seed: float(np.mean(v)) for seed, v in per_seed.items()}, se

    res = []
    for name, (xa, ya, measures) in PAIRS.items():
        reach = min(sig[id(r)][100] for a in xa + ya for r in by_arm[a].values())
        Ts = list(range(250, int(reach) + 1, 250))
        for form, T in [("first25", None)] + [("at_T", T) for T in Ts]:
            for m in measures:
                x, sex = side(xa, m, form, T)
                y, sey = side(ya, m, form, T)
                se = float(np.sqrt((sex ** 2 + sey ** 2) / 2))
                j = judge(x, y, se)
                k = 1000 if form == "first25" else 1  # per 1,000 signal groups
                res.append({"comparison": name, "form": form, "T": T, "headline_T": T == Ts[-1], "measure": m,
                            "scale": "per 1k signal groups" if k == 1000 else "gain",
                            "depth2_mean": round(np.mean(list(x.values())) * k, 6),
                            "depth4_mean": round(np.mean(list(y.values())) * k, 6),
                            "n_seeds": f"{len(x)}/{len(y)}", "diff": round(j["diff"] * k, 6),
                            "noise": round(j["noise"] * k, 6), "two_se": round(2 * se * k, 6),
                            "all_seeds": j["all_seeds"], "verdict": j["verdict"],
                            "depth2_seed_values": " ".join(f"{x[s] * k:.4f}" for s in sorted(x)),
                            "depth4_seed_values": " ".join(f"{y[s] * k:.4f}" for s in sorted(y))})
    tab = pd.DataFrame(res)
    tab.to_csv(out / "f2_equal_signal_tests.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_columns", 20):
        print(tab.drop(columns=["depth2_seed_values", "depth4_seed_values", "scale", "headline_T"]).to_string())


def plot(out: Path) -> None:
    plot_style()
    plt.rcParams.update({"font.size": 13})
    curves = pd.read_csv(out / "f2_gain_curves.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    for ax, m, lab in zip(axes, ("M1r", "M1r_n"),
                          ("gain on its depth's 3 cell tests (M1r)", "share of room gained (M1r / (1 − start))")):
        ax.axhline(0, color="0.4", lw=0.8)
        for (arm, seed), g in curves.groupby(["arm", "seed"]):
            ax.plot(g.signals, g[m], color=DEPTH_COLOR[depth_of(arm)], ls=BAND_LS[arm.split("_")[1]], lw=0.8,
                    alpha=0.45)
        for arm, g in curves.groupby("arm"):
            mean = g.groupby("step")[["signals", m]].mean()
            ax.plot(mean.signals, mean[m], color=DEPTH_COLOR[depth_of(arm)], ls=BAND_LS[arm.split("_")[1]], lw=2.8,
                    marker="o", markersize=5)
        ax.set_xlabel("running total of signal groups (count)")
        ax.set_ylabel(lab)
        ax.set_xlim(0, None)
    handles = ([Line2D([], [], color=DEPTH_COLOR[d], lw=2.8, label=f"depth {d}") for d in (2, 4)]
               + [Line2D([], [], color="0.35", ls=BAND_LS[b], lw=2, label=f"{b} p band") for b in BANDS])
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("At equal signal totals, depth 2 gains more than depth 4\n"
                 "thin: one run (30); bold: mean of 5 seeds; points at steps 0, 25, 50, 75, 100", fontsize=14)
    save(fig, out, "f2_gain_curves")

    sl = pd.read_csv(out / "f2_interval_slopes.csv")
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    ax.axhline(0, color="0.4", lw=0.8)
    for arm, g in sl.groupby("arm"):
        agg = g.groupby("interval").agg(x=("signals_mid", "mean"), y=("M1r_per_1k", "mean"),
                                        sd=("M1r_per_1k", "std")).sort_values("x")
        ax.errorbar(agg.x, agg.y, yerr=agg.sd, color=DEPTH_COLOR[depth_of(arm)], ls=BAND_LS[arm.split("_")[1]],
                    lw=2.4, marker="o", markersize=5, capsize=3)
    ax.set_xlabel("running total of signal groups at the interval's middle (count)")
    ax.set_ylabel("M1r gain per 1,000 signal groups\nin each 25-step interval")
    ax.legend(handles=handles, loc="upper right")
    ax.set_title("Gain per signal group falls during most runs (not depth 4 high p)\n"
                 "mean of 5 seeds per arm, bars ±1 sd; one point per 25-step interval", fontsize=14)
    save(fig, out, "f2_interval_slopes")


def save(fig, out: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {out}/{name}.png, .pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "figures/depth-passrate-grid"))
    ap.add_argument("--plot-only", action="store_true", help="redraw the figures from the CSVs (no run folders)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        compute(out)
    plot(out)


if __name__ == "__main__":
    main()
