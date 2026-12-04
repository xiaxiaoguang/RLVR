"""Figure Z3: training reward and the share of groups with a signal, per step, for the six grid arms.

    .venv/bin/python experiments/depth-passrate-grid/analysis/z3_signal_curves.py [--out figures/depth-passrate-grid]

Reads metrics.jsonl of the 30 grid runs (rlvr.analysis.run_folders("grid"); arm from summary.json's dataset name,
seed from summary.json). Each row of metrics.jsonl is one training step (1..100) and holds:
  mean_reward  the mean reward of the step's rollouts (64 prompts x 8 answers): the training pass rate
  signal_frac  the share of the step's 64 groups whose 8 answers were not all right or all wrong (the groups
               that give GRPO a gradient)
For each arm and step: the mean over the 5 seeds (line) and the min and max over the seeds (shaded band).

Choices:
  - No smoothing: the mean over 5 seeds of 64 groups is smooth enough to read, so the figure shows raw per-step
    means.
  - Two panels side by side (reward, signal share), shared step axis, the six arms colored by ARM_COLOR. Both
    y axes run 0 to 1 (both are shares).
  - The script prints, for each arm, the mean signal share over steps 1-10 and 91-100 (seed means) and the first
    step from which the seed-mean signal share stays below 0.2; these numbers go in the report, not on the figure.

Outputs in --out (default figures/depth-passrate-grid under the repo root): z3_signal_curves.csv (one row per arm
and step: n_seeds, then mean, min and max of mean_reward and of signal_frac). plot_figures.py draws
z3_signal_curves.png and .pdf from it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from rlvr.analysis import arm_of, run_folders, summary
from rlvr.config import ROOT
from rlvr.io import read_jsonl

GRID_ARMS = ("d2H_low", "d2H_mid", "d2H_high", "d4H_low", "d4H_mid", "d4H_high")
COLS = ("mean_reward", "signal_frac")
NAME = "z3_signal_curves"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "figures/depth-passrate-grid"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for f in run_folders("grid"):
        s = summary(f)
        for m in read_jsonl(f / "metrics.jsonl"):
            rows.append({"arm": arm_of(s["dataset"]), "seed": s["seed"], "step": m["step"],
                         **{c: m[c] for c in COLS}})
    raw = pd.DataFrame(rows)
    assert len(raw) == 30 * 100 and raw.groupby("arm").seed.nunique().eq(5).all(), "expected 6 arms x 5 seeds x 100 steps"

    g = raw.groupby(["arm", "step"])
    df = g.size().rename("n_seeds").to_frame()
    for c in COLS:
        for agg in ("mean", "min", "max"):
            df[f"{c}_{agg}"] = g[c].agg(agg)
    df = df.reset_index()
    df["arm"] = pd.Categorical(df.arm, GRID_ARMS, ordered=True)
    df = df.sort_values(["arm", "step"]).round(6)
    df.to_csv(out / f"{NAME}.csv", index=False)

    for a in GRID_ARMS:
        d = df[df.arm == a].set_index("step").signal_frac_mean
        above = d[d >= 0.2]
        stays_below = int(above.index.max()) + 1 if len(above) else 1
        print(f"{a:9s} signal share steps 1-10 {d.loc[1:10].mean():.3f}  91-100 {d.loc[91:100].mean():.3f}  "
              f"stays below 0.2 from step {stays_below if stays_below <= 100 else 'never'}  "
              f"reward 1-10 {df[df.arm == a].set_index('step').mean_reward_mean.loc[1:10].mean():.3f}  "
              f"91-100 {df[df.arm == a].set_index('step').mean_reward_mean.loc[91:100].mean():.3f}")


if __name__ == "__main__":
    main()
