# Figures: A against C, read as mixed-depth runs (F1)

These figures use the 8 runs of Experiment 2 of the five-day plan. A gives each problem the same chance. C gives a problem a chance that follows p(1 − p). The pool has depth-2 and depth-4 problems. Each sampler has 4 seeds and 250 steps. The main analysis of these runs is `experiments/sampler-ac/analysis/ac_analysis.py`.

The figures ask a different question. One model trains on both depths at once. Is a depth-4 signal worth less than a depth-2 signal inside that model? This is claim 1. The grid showed it first, in `z1_gain_vs_signal`.

Only the CSV files are in git. To see the figures, run `.venv/bin/python experiments/sampler-ac/analysis/f1_plot.py`. It draws each figure as a PNG and a PDF beside its CSV. It needs no run folders. The script `experiments/sampler-ac/analysis/f1_mixed_depth.py` reads the runs and writes all the CSV files. Its header gives the meaning of each number, the tests and the rule. It also lists the choices made after the data were seen.

| Figure | What it shows | Script |
| --- | --- | --- |
| `f1_cumulative_gain` | The gain on the three cell tests of a depth (M1r), against the signal groups of that depth so far. Thick lines: mean of 4 seeds. Thin lines: single seeds. Dashed: the grid's Z1 line. Depth 2 rises like the grid at first and then levels off. Depth 4 first falls. In C it then climbs back. The model trains on depth 2 at the same time. So the depth-4 curve is not the value of a depth-4 signal. | `f1_mixed_depth.py`, `f1_plot.py` |
| `f1_sensitivity` | Steps 0 to 100. The x axis is an assumed effect of depth-2 signals on depth-4 accuracy. The solid line is the value of 1,000 depth-4 signal groups that this effect implies. The dashed line is the depth-2 value. Claim 1 holds right of the dot. The shaded bands show what the grid measured: the depth-2 arms' effect on depth 4, and the depth-4 arms' own value. | `f1_mixed_depth.py`, `f1_plot.py` |

Supporting CSV files (no figure):

- `f1_windows.csv`: one row per run, 50-step window and depth. It gives the groups drawn, the signal groups, the answer length and reward of the signal groups, and the gains.
- `f1_rates.csv`: the gain per 1,000 signal groups of the same depth, per run.
- `f1_rates_rule.csv`: the rule for "better" on depth 2 against depth 4.
- `f1_decomposition.csv`: the two-signal model, fitted from the mixed runs alone, beside the grid's values.
- `f1_grid_rates.csv`: the gain of each grid arm at depths 2 and 4, per 1,000 of its own signal groups, at step 100.

The rule for "better" is the project's rule (`judge_late` in `rlvr/analysis.py`). A difference must be more than 2 noise and more than 2 se on seeds 0 to 2. Seed 3 must show the same sign.
