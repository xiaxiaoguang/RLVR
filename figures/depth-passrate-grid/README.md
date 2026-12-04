# Figures: grid of depth and pass rate (and A against C)

The experiment and its commands: [`experiments/depth-passrate-grid/`](../../experiments/depth-passrate-grid/README.md). Only the CSV files are in git. To see the figures, run `.venv/bin/python experiments/depth-passrate-grid/analysis/plot_figures.py`. It draws each figure as a PNG and a PDF beside its CSV and needs no run folders. A script in `experiments/depth-passrate-grid/analysis/` (column Script) reads the runs and writes the CSV of each figure. Its header says what the script reads, what it computes and which choices the figure makes. To remake the CSV files from the runs, run step 4 of the experiment's README.

| Figure | What it shows | Script |
| --- | --- | --- |
| `z1_gain_vs_signal` | Gain on the arm's own depth (M1r) against the number of groups with a signal, one point per run, after 50 and 100 steps. H1 predicts one line. The data give one line for depth 2 and a flatter one for depth 4. | `z1_gain_vs_signal.py` |
| `z1b_gain_vs_signal_m1` | The same with M1, the arm's own cell test. The high arms start at 1.00 on that test, so they sit at 0. | `z1_gain_vs_signal.py` |
| `z2_transfer_grid` | Change in accuracy for 8 training arms (6 grid arms at step 100, A and C at step 250) at test depths 2 to 5. The tests at depths 3 and 4 include D3 and D4, which were added after the first results. | `z2_transfer_grid.py` |
| `z3_signal_curves` | Training reward and share of groups with a signal for each step of the six grid arms (mean and range of 5 seeds). | `z3_signal_curves.py` |
| `z4_errors` | Error analysis of D-mid (depth 2) against E-mid (depth 4) at depths 4 and 5. It shows the type of the first wrong line, the error rate of each third of the chain, and the problems fixed and broken. `z4_errors_by_arm.csv` holds all six arms. | `z4_errors.py` |
| `z4b_first_error_position` | Where the first error falls in wrong answers, relative to the chain length. | `z4_errors.py` |
| `z5_step_score` | Change in the step score (correct leading step lines) at depth 5 for the 8 arms, one dot per seed. | `z5_step_score.py` |
| `f2_gain_curves` | Gain on the arm's own depth (M1r, and M1r / room) against the running total of signal groups. The cell test ran at steps 0, 25, 50, 75 and 100. Each run is one thin line, and seed means are bold. At every equal running total, depth 2 is ahead of depth 4. This figure is not drawn by `plot_figures.py`: redraw it with `f2_gain_curves.py --plot-only`. | `f2_gain_curves.py` |
| `f2_interval_slopes` | M1r gain per 1,000 signal groups in each 25-step interval, seed means per arm (±1 sd). This is the bend of the curves: gain per signal group falls during the run, except in depth 4 high p. Drawn by `f2_gain_curves.py`. | `f2_gain_curves.py` |
| `f2_equal_signal_tests.csv` | The rule for "better", depth 2 against depth 4 at equal signal totals. It tests gain per signal group in steps 0–25 and gain at common running totals T. Pairs: mid, low, high, and the depth rows. Table only, no figure. | `f2_gain_curves.py` |

A star or bold value in a figure means that the change passes the project's rule for "better": more than 2 noise and more than 2 se on seeds 0 to 2, with the same sign on the later seeds (`rlvr/analysis.py`).
