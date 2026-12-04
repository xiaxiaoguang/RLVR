# Sampler comparison: random sampling (A) against the p(1 − p) sampler (C)

GRPO on `pt-tree-mix-cf0.0035-s0` with the full pilot pool (40,000 candidates of depths 2 and 4, without the problems of the test sets). Both arms use the same rows in the same order. Only the sampler differs:

- A: `static`, shuffled epochs over the pool.
- C: `learnability`, chance proportional to p(1 − p). The value of p starts from the first label and then follows the run's rewards.

The question: does the p(1 − p) sampler learn more, or learn the same with less compute? Each arm has 4 seeds (0 to 3) and 250 steps, so there are 8 runs. The runs used the machine, tests and rule for "better" of the grid: [`experiments/depth-passrate-grid/`](../depth-passrate-grid/README.md).

## Files

| Path | What it is |
| --- | --- |
| `run/queue_ac_seeds0123.txt` | The 8 runs, one line `<seed> <dataset stem>` each, for `scripts/queue_runs.sh`. |
| `analysis/ac_analysis.py` | The measures (change on E2 at each depth, per signal group, the number of signal groups) and the rule for "better" (its header defines both). |

The set definitions are `configs/datasets/ac_A_pool.yaml` and `configs/datasets/ac_C_pool.yaml`. Their headers give the build command. The larger tests at depths 3 and 4 for A and C are in the grid's `analysis/d34_analysis.py`. A and C also appear as two rows of the grid's transfer figure (`figures/depth-passrate-grid/`).

## Commands, in order (from the repo root)

```bash
# 1. the two sets (CPU), as in the header of configs/datasets/ac_C_pool.yaml
python scripts/build_dataset.py configs/datasets/ac_A_pool.yaml configs/datasets/ac_C_pool.yaml \
    --config checkpoints/tree-v1/pt-tree-mix-cf0.0035-s0/run_config.yaml \
    --pool runs/tree-v1/pt-tree-mix-cf0.0035-s0/calib/pilot_candidates.jsonl
# 2. on the rented machine, after scripts/remote_setup.sh
bash scripts/queue_runs.sh ac 4 experiments/sampler-ac/run/queue_ac_seeds0123.txt rl.gen_batch_size=32 rl.steps=250
# 3. analysis, with the run folders in runs/tree-v1/
#    (to download them: section "Experiments and figures" of the repo README)
.venv/bin/python experiments/sampler-ac/analysis/ac_analysis.py --out <new folder>
```
