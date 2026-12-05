"""G5, G6 and G2 of README.md beside analysis/ (stub: the measures and comparisons are fixed; the code is not written).

    .venv/bin/python experiments/depth-followup/analysis/followup_analysis.py --out <new folder>

Runs (runs/tree-v1/, rl-pt-tree-mix-cf0.0035-s0-<stem>-G8-s<seed>[-partial]):
  G5  fu_d2H_mid_s{5,6,7} (arm d2H_mid), fu_d4H_mid_s{5,6,7} (arm d4H_mid), seeds 5-7; compared with the grid's
      grid_d{2,4}H_mid_s{0-4} runs for the sign of the earlier result and the 8-seed means
  G6  grid_d4H_mid_s{0-4}-...-partial (arm d4H_mid_partial) against the binary grid_d4H_mid_s{0-4} runs, paired by seed
  G2  fu_mix_mid_s{0,1,2} (arm mix_mid) against grid_d2H_mid_s{0,1,2} and grid_d4H_mid_s{0,1,2}
Measures, with the grid's definitions and code (experiments/depth-passrate-grid/analysis/):
  M1, M1r, M3, M5     grid_analysis.py (Run.value; for the mix: M1 on cell:d2H_mid and on cell:d4H_mid, M1r on the
                      depth-2 row and on the depth-4 row; M3 = E2d5+D5)
  P_d3, P_d4          d34_analysis.py (E2 depth K + DK pooled; final DK from runs/tree-v1/eval_d34/<run>/)
  S5                  z5_step_score.py (E2d5+D5 step score from eval_problems.jsonl)
  Z4 thirds (G6)      z4_errors.py (error rate of a step reached with all earlier lines right, middle and last thirds,
                      depth 5)
  signal groups       binary runs: round(signal_frac x 64) summed over steps 1-100 (as the grid);
                      G6: Sig_bin and Sig_part, G2: per depth, both from followup_signals.signals()
The rule: rlvr.analysis.judge, with the se of each measure as its grid script computes it.
  G5: seeds 5-7 mapped to the positions of seeds 0-2; "confirmed" = the pass test holds with the sign of the grid's
      5-seed mean (no confirming seeds).
  G6: judge(partial, binary) as in the grid (seeds 0-2 candidate, seeds 3-4 confirm); also the count of seed pairs
      with partial > binary.
  G2: judge on seeds 0-2 only (every verdict at most a candidate); the ratio mix / D-mid on depth-2 M1r.
Output in --out: report.md, values.csv, comparisons.csv.
"""
raise SystemExit("header only: the code is in g5_analysis.py, g6_analysis.py and g2_analysis.py beside this file")
