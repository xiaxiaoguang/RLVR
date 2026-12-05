# Follow-up of the grid: four planned tests (G1, G5, G6, G2)

Pre-registered 2026-12-04T0422Z, before any run of this folder. After the first result arrives, nothing below changes
without a dated note that says what changed and why.

The grid ([`experiments/depth-passrate-grid/`](../depth-passrate-grid/README.md)) found two things that these
tests check:

- Claim 1: at the same start pass rate p, a signal on a depth-4 problem gives less gain on its own type of problem
  than a signal on a depth-2 problem (D-mid against E-mid, M1 and M5). Its weak point: greedy accuracy on the two
  cell tests starts at .80 and .89, so the two arms had different room.
- Claim 2: depth-2 training loses skill at depths 4 and 5, and depth-4 training gains a little. The depth-4 gains
  passed the rule only on the larger tests D3 and D4. These tests were made after the results were seen.

| Test | Question | Arms and seeds | Runs |
| --- | --- | --- | --- |
| G1 | Does claim 1 hold on sampled pass rates (both cells start near .5)? | The base model and the 30 final grid checkpoints, scored again | 0 (31 scoring jobs) |
| G5 | Do the claim-2 effects at depth 4 hold as a planned test on new seeds? | D-mid and E-mid, seeds 5, 6, 7 | 6 |
| G6 | Is a depth-4 signal worth less because a pass/fail reward cannot say which step failed? | E-mid with the partial reward, seeds 0 to 4, on the sets of the binary E-mid seeds 0 to 4 | 5 |
| G2 | Does a half-and-half mix keep the depth-2 gain and avoid the depth-4 loss? | Mix of D-mid and E-mid, seeds 0, 1, 2 | 3 |

## What all four share

- Base model: `pt-tree-mix-cf0.0035-s0`.
- Run settings: the grid's `configs/rl/grid.yaml` and `rl.gen_batch_size=32`. That is 100 steps and 64 problems of
  8 answers each, at temperature 1. The full test (E1 to E4 and D5) runs at steps 0, 50 and 100. The cell test runs
  every 25 steps. The final checkpoint is kept.
- Machine: one machine with four RTX 4090 GPUs, as for the grid.
- After training, `scripts/eval_ckpt.py` scores each new final checkpoint on D3 and D4, as the grid's
  `run/eval_d34.sh` did.
- Names and measures: the grid's (`experiments/depth-passrate-grid/analysis/grid_analysis.py`, `d34_analysis.py`,
  `z5_step_score.py`). Accuracy is the share of right final answers with greedy answers. Each change is from step 0
  to step 100.

| Name | Definition |
| --- | --- |
| M1 | Accuracy on the arm's own cell test (200 problems of `cell.jsonl`) |
| M1r | Mean of the accuracies on the three cell tests of one depth (low, mid, high) |
| M3 | Accuracy on E2 depth 5 and D5 pooled (1,950 problems) |
| P_d3, P_d4 | Accuracy on E2 depth K and DK pooled (3,450 problems). Step 0 comes from the base model's D3/D4 scores. |
| S5 | Depth-5 step score: mean number of leading correct step lines of the greedy answer, on E2 depth 5 and D5 pooled (as Z5) |
| Signal groups | Groups of 8 answers with both right and wrong final answers, steps 1 to 100. For binary runs: `signal_frac` × 64 from `metrics.jsonl`. |
| M5, M5r | M1 or M1r divided by the number of signal groups |

The rule for "better" is the grid's rule (`rlvr/analysis.py`, `judge`):

- The noise is the standard deviation over seeds, pooled over the two arms.
- Two arms differ if both conditions hold: the difference of their means is larger than 2 × the noise, and it is
  larger than 2 × the sampling error of the test.
- A difference on seeds 0 to 2 is a candidate. When seeds 3 and 4 show the same sign, it is a result.
- Report means over seeds with the number of seeds. Never report the best run.
- Some tests below need a different last step. Each such test says so.

A fact from the grid limits what these tests can show. The seed noise is small: the standard deviation over 5 seeds
is .002 for P_d4 and .004 to .009 for M1 of the two middle arms. So the sampling error of the test decides. More
seeds add little power on a fixed test set.

## G1: sampled pass rates on the cell tests

Question: compare D-mid and E-mid with the sampled pass rate in place of greedy accuracy. Does D-mid still gain more
for each signal? The sampled pass rate starts near .5 for both cells by construction (first label .3 to .7). Greedy
accuracy starts at .80 and .89.

Arms: the base model and the final checkpoints of all 30 grid runs (6 arms × 5 seeds). There is no training.

Scoring: `scripts/score_files.py` on `cell.jsonl` (1,000 problems). Each problem gets 8 answers at the checkpoint's
temperature (1.0) and length limit (768 tokens). This is the same sampling as in a training step and in step 0 of
the grid plan. The pass rate of a problem is the share of its 8 answers with the right final answer (binary reward).

Measures (change from the base model to the final checkpoint):

| Name | Definition |
| --- | --- |
| M1s | Mean sampled pass rate on the arm's own cell test |
| M1rs | Mean of the sampled pass rates on the three cell tests of the arm's depth |
| M5s, M5rs | M1s or M1rs divided by the arm's signal groups (the same counts as the grid's M5) |

Sampling error (as Z5 does for the step score):

- se = sd / √n. Here sd is the standard deviation of the per-problem pass rates at the final checkpoint. Take it in
  each run, then combine it over the arm's seeds as the root mean square.
- M1rs takes √(Σ se_i²) / 3 over its three tests.
- D-mid and E-mid use different tests. So for their comparison, se is the root mean square of the two arms' se (as
  the grid's M1).
- M5s and M5rs divide se by the mean number of signal groups of both arms.

Comparisons:

1. Primary: D-mid against E-mid on M5s. Secondary: the same on M1s.
2. Each arm against its start on M1s (y = 0).
3. Figure Z1 again, with M1rs per 1,000 signal groups for all 30 runs. The three pairs of bands (d2 low against d4
   low, mid against mid, high against high) on M5rs.

Predictions:

- D-mid has a larger M5s than E-mid (result).
- The ratio is smaller than the greedy ratio of 5.6. In the old 150-step D-vs-E runs, step 0 measured sampled rises
  on new cell problems of +.357 (depth 2) and +.316 (depth 4).
- If M5s does not differ by the rule, claim 1 holds on greedy accuracy only. The talk must then say so.

## G5: new seeds of D-mid and E-mid

Question: do the depth-4 effects of claim 2 hold as a planned test? The test D4 was made before these seeds existed.

Arms: D-mid (`fu_d2H_mid_s5`, `_s6`, `_s7`) and E-mid (`fu_d4H_mid_s5`, `_s6`, `_s7`), seeds 5, 6 and 7.

- Each seed draws its own set with the grid's method (`run/make_followup_sets.py`). To prove the method, the script
  rebuilds the grid's seeds 0 to 4 byte for byte.
- The supply limits the differences. A new E-mid set shares 997 to 1,011 of its 1,068 problems with each earlier
  E-mid set. A new D-mid set shares 861 to 883. So G5 repeats the training randomness more than the choice of
  problems.
- The prefix `fu_` keeps these runs out of the grid's analysis scripts.

Measures: P_d4 (primary), M3, S5, P_d3, M1, M5.

Comparisons use seeds 5 to 7 only. The rule's pass test is applied to the three new seeds. "Confirmed" means that it
passes with the sign of the grid's 5-seed result. There are no later seeds: the grid result is the first sample, and
seeds 5 to 7 are the replication.

| No. | Comparison | Grid result (5 seeds) | Prediction |
| --- | --- | --- | --- |
| 1 | E-mid against its start on P_d4 | +.036 (2 se .014) | confirmed, positive |
| 2 | D-mid against its start on P_d4 | −.055 (2 se .011) | confirmed, negative |
| 3 | E-mid against D-mid on P_d4 | +.091 | confirmed, positive |
| 4 | E-mid and D-mid against their start on M3 and S5 | M3 +.018 and −.011. S5 +.093 and −.075. | same signs. M3 of E-mid can fail the 2 se bar. |
| 5 | D-mid against E-mid on M5 (claim 1 again) | 5.5 against 1.0 (× 10⁻⁵) | confirmed, D-mid larger |

Also reported: the means of each arm over all 8 seeds (0 to 7).

## G6: partial-credit reward

Question: figure Z4 shows that the errors at depths 4 and 5 are tree-tracking errors in middle and late steps. Is a
depth-4 signal worth less because a pass/fail reward cannot say which step failed? Then a reward that gives credit
for each right step makes depth-4 training teach more.

Arms: E-mid with `rl.reward=partial`, seeds 0 to 4.

- The partial reward (`rlvr/rewards.py`) is the share of step lines that equal the reference, position by position.
  The last line is the final answer. An answer without `<eos>` gets 0.
- The runs use the same files `grid_d4H_mid_s0` to `_s4` as the binary E-mid seeds 0 to 4. Only the reward differs,
  so seed s of partial and seed s of binary are a pair.
- `rl.tag=partial` makes the run names end in `-partial`. The grid scripts skip such names.

Measures:

- Primary: P_d4 and M1 (own cell, the claim-1 measure).
- Secondary: M3, S5, M1r, and the Z4 error rate in the middle and last thirds of depth-5 problems (the error rate of
  a step reached with all earlier lines right).
- Two signal counts, both reported:
  - Sig_part: groups whose partial rewards are not all equal (`signal_frac` × 64 as logged). With a partial reward,
    a group of 8 right answers still has equal rewards, so Sig_part is only a little above Sig_bin. (Corrected
    2026-12-04, after the runs: this line said that almost every group counts. The runs gave 4,012 of 6,400 groups,
    about 70 more than Sig_bin; `analysis/g6_analysis.py`.)
  - Sig_bin: groups with both right and wrong final answers, counted again from the logged answers with the binary
    reward (`analysis/followup_signals.py`). M5 of G6 uses Sig_bin, so it compares with the binary runs.
- `mean_reward` and `reward_d4` in `metrics.jsonl`, and the training reward in `summary.json`, are partial rewards.
  Do not compare them with the binary runs.

Comparisons: partial against binary E-mid with the grid's rule (seeds 0 to 2 give a candidate, seeds 3 and 4
confirm). Also the number of seeds, out of 5 pairs, in which partial is above binary.

Predictions:

- Partial is above binary on S5, because the reward pays for the steps that S5 counts.
- The test of the question is P_d4 and M1. If partial is above binary there (result), the pass/fail reward is part
  of the reason that a depth-4 signal is worth less. If not, the step-credit explanation is not supported.
- Partial can also be below binary on final-answer accuracy. The reason would be that the reward pays for early
  steps also in a wrong answer. That is a result too, and the report says so.

## G2: the mixed set

Question: a set has half depth-2 and half depth-4 problems. Does it keep the depth-2 gain and avoid the depth-4 loss?
A yes gives a practical rule: keep deep problems in the data.

Arms: `fu_mix_mid_s0`, `_s1`, `_s2`, seeds 0, 1, 2.

- Seed s takes 534 problems of `grid_d2H_mid_s<s>` and 534 of `grid_d4H_mid_s<s>` (`run/make_followup_sets.py`).
  The mix has the same second-label histogram as both middle sets.
- Size (1,068), steps and tests are those of the grid.
- The comparison arms are D-mid and E-mid seeds 0 to 2, the sets that the mix was cut from.

Measures: M1r at depth 2 (the cell tests of depth 2) and P_d4 (primary). Also M1 on both middle cells, E2 depth 2,
P_d3, M3, S5, and the signal groups of each depth, counted from `rollouts.jsonl`.

Comparisons:

| No. | Comparison | Prediction |
| --- | --- | --- |
| 1 | Mix against its start on depth-2 M1r | positive, passes |
| 2 | Mix against D-mid on depth-2 M1r | mix smaller, because it sees half as many depth-2 problems. Reported as the ratio mix / D-mid, predicted .5 or more. |
| 3 | Mix against its start on P_d4 | no loss: not a negative candidate |
| 4 | Mix against D-mid on P_d4 | mix larger, passes |
| 5 | Mix against E-mid on P_d4 | reported, no prediction |

If 1, 3 and 4 hold and the ratio in 2 is .5 or more, the practical rule is supported. With three seeds, every
verdict is at most a candidate. The report must say so.

## Order of the queue

The queue is `run/queue_followup.txt`, with four workers.

1. G6 and G5 go first, two of each in each round.
2. The G1 scores of D-mid and E-mid come after the first round. So their 10 checkpoints have 35 minutes to upload
   while the first round trains, and the claim-1 answer arrives about an hour after the start.
3. G2 comes after G6 and G5.
4. The G1 scores of the other four arms (for the Z1 figure) come last. They are short, so they fill the GPUs that
   otherwise wait for the last training runs.

## Files

| Path | What it is |
| --- | --- |
| `run/make_followup_sets.py` | Makes the G5 and G2 sets. Checks them and the grid method (header). |
| `run/queue_followup.sh` | The queue runner: training lines with their own overrides, D3/D4 after each run, G1 scoring lines (header). |
| `run/queue_followup.txt` | The queue: 14 training runs and 31 scoring jobs. |
| `run/push_ckpts.sh` | On the user's machine: copies the 30 grid checkpoints to the instance in queue order, checks SHA256, writes `.uploaded` (header). |
| `run/pull_runs.sh` | On the user's machine: copies the follow-up outputs back every 5 minutes while the queue runs (header). |
| `analysis/g1_sampled.py` | G1: the measures M1s, M1rs, M5s, M5rs and the comparisons above (header). |
| `analysis/followup_signals.py` | Signal groups counted again from `rollouts.jsonl`: binary-equivalent (G6) and for each depth (G2). |
| `analysis/followup_analysis.py` | G5, G6, G2: the measures and comparisons, written before the runs (header only, no code). |
| `analysis/g5_analysis.py` | G5: the comparisons above (header). |
| `analysis/g6_analysis.py` | G6: the comparisons above (header). |
| `analysis/g2_analysis.py` | G2: the comparisons above, and a comparison with the single-depth runs that was not planned (header). |

The sets and their report are in `data/tree-v1/datasets/pt-tree-mix-cf0.0035-s0/` (`fu_*.jsonl`,
`fu_sets.meta.json`, `fu_sets.report.md`). Their origin is in `data/tree-v1/_provenance.md`.

## Commands, in order (from the repo root)

```bash
# 1. data (CPU), to a new folder; then move the fu_* files into data/tree-v1/datasets/pt-tree-mix-cf0.0035-s0/
.venv/bin/python experiments/depth-followup/run/make_followup_sets.py --out <new folder>
# 2. on the rented machine, in /root/RLVR, after scripts/remote_setup.sh. At the same time, on the user's machine:
#    bash experiments/depth-followup/run/push_ckpts.sh <port> <host>   (the G1 lines wait for each .uploaded)
#    bash experiments/depth-followup/run/pull_runs.sh <port> <host> <scratch folder>
bash experiments/depth-followup/run/queue_followup.sh followup 4 experiments/depth-followup/run/queue_followup.txt rl.gen_batch_size=32
# 3. analysis, with the run folders in runs/tree-v1/
#    (to download them: section "Experiments and figures" of the repo README)
.venv/bin/python experiments/depth-followup/analysis/g1_sampled.py --out <new folder>
.venv/bin/python experiments/depth-followup/analysis/g5_analysis.py --out <new folder> --fig figures/depth-followup
.venv/bin/python experiments/depth-followup/analysis/g6_analysis.py --out <new folder>   # figures: figures/depth-followup
.venv/bin/python experiments/depth-followup/analysis/g2_analysis.py --out <new folder>   # figures: figures/depth-followup
```
