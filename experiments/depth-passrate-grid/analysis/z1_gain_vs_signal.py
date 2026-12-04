"""Figure Z1: the gain on the arm's depth against the number of signal groups, one point per grid run.

    .venv/bin/python experiments/depth-passrate-grid/analysis/z1_gain_vs_signal.py [--out figures/depth-passrate-grid]

Reads the 30 grid runs (rlvr.analysis.run_folders("grid")): summary.json, metrics.jsonl and eval_problems.jsonl of
each. The measures and the signal count come from grid_analysis.py (its Run class, imported, not copied):
  x  signal groups in steps 1..S: the sum over those steps of round(signal_frac x prompts_per_step)
  y  z1_gain_vs_signal:     M1r, the change from step 0 to step S of the mean greedy accuracy on the three cell
                            tests of the arm's depth (low, mid, high; unweighted mean)
     z1b_gain_vs_signal_m1: M1, the change on the arm's own cell test
Two panels: S = 50 and S = 100. Color = training depth (DEPTH_COLOR), marker = pass-rate band (BAND_MARKER).

Choices:
  - One least-squares line through the origin per depth (slope = sum(x y) / sum(x^2) over that depth's 15 runs),
    drawn from 0 to the depth's largest x. It is a visual guide for "one curve or two" (H1 says one curve for
    both depths), not a fitted model; no claim about its shape is made.
  - The step-0 accuracy of each cell test is read from the runs and printed under the plot, because the tests
    start at very different levels (some at 1.00, where no gain is possible). The script stops if two runs
    disagree on a step-0 accuracy (all runs start from the same base model and decode greedily).

Outputs in --out (default figures/depth-passrate-grid under the repo root): <name>.csv (one row per run and S: arm,
depth, band, seed, step, signals, change, slope of the depth's guide line, the measure, the step-0 accuracy of the
arm's own cell test). plot_figures.py draws <name>.png and <name>.pdf from it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from rlvr.analysis import BANDS, depth_of, load_tests, run_folders
from rlvr.config import ROOT

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid_analysis import STEPS, Run  # noqa: E402

FIGS = {"z1_gain_vs_signal": "M1r", "z1b_gain_vs_signal_m1": "M1"}  # name -> measure


def step0_table(runs: list[Run]) -> dict[str, float]:
    """Cell test name (e.g. d2H_mid) -> its step-0 greedy accuracy, checked equal across runs."""
    out: dict[str, float] = {}
    for d in (2, 4):
        for b in BANDS:
            vals = {r.acc(0, f"cell:d{d}H_{b}") for r in runs}
            if len(vals) != 1:
                raise SystemExit(f"step-0 accuracy of cell:d{d}H_{b} differs between runs: {sorted(vals)}")
            out[f"d{d}H_{b}"] = vals.pop()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "figures/depth-passrate-grid"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    folders = run_folders("grid")
    tests = load_tests()
    runs = [Run(f, tests) for f in folders]
    assert len(runs) == 30, f"expected 30 grid runs, found {len(runs)}"
    start = step0_table(runs)

    for name, measure in FIGS.items():
        rows = []
        for r in runs:
            for S in STEPS:
                change, _ = r.value(measure, S)
                rows.append({"arm": r.arm, "depth": depth_of(r.arm), "band": r.arm.split("_")[1], "seed": r.seed,
                             "step": S, "signals": r.signals[S], "change": round(change, 6)})
        df = pd.DataFrame(rows).sort_values(["step", "depth", "band", "seed"]).reset_index(drop=True)
        slope = {(S, d): float((g.signals * g.change).sum() / (g.signals ** 2).sum())
                 for (S, d), g in df.groupby(["step", "depth"])}
        df["slope_depth"] = [round(slope[(S, d)], 9) for S, d in zip(df.step, df.depth)]
        df["measure"] = measure
        df["step0_own_cell"] = [round(start[a], 6) for a in df.arm]
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}: slopes per 1k signal groups", {f"S{S} d{d}": round(v * 1000, 4) for (S, d), v in slope.items()})
    print("step-0 accuracies", start)


if __name__ == "__main__":
    main()
