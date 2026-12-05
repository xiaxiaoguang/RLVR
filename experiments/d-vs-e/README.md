# D-vs-E comparison: same pass rate, different depth

GRPO on `pt-tree-mix-cf0.0035-s0` with three training sets of 500 problems each. No problem in a set is
skippable. Every problem has a second pass-rate estimate (`p_hat_relabel`) in [0.4, 0.6]. All sets have the same
input-length mix. The sets differ in depth and function group. Each arm gets 5 seeds, so there are 15 runs.
The design and the decision rule are in [`docs/design.md`](../../docs/design.md) ("Matched cells (v2)",
"Decision rules"). How RL runs are set up, and what earlier runs measured, is in [`docs/rl.md`](../../docs/rl.md).

| arm | spec | cell |
| --- | --- | --- |
| D-L | [`de_d2L_500`](../../configs/datasets/de_d2L_500.yaml) | depth 2, group L |
| D-H | [`de_d2H_500`](../../configs/datasets/de_d2H_500.yaml) | depth 2, group H |
| E | [`de_d4H_500`](../../configs/datasets/de_d4H_500.yaml) | depth 4, group H |

Runs use the design defaults with no override: 500 steps, B 64, G 8, T 1, lr 1e-5, static sampler, token
loss. The limit of 768 new tokens comes from the checkpoint. `data.p_init_labels` stays on. With the static
sampler it only sets the starting value of the logged p(t), not which problems are drawn.

## Commands, in order (from the repo root)

```bash
M=pt-tree-mix-cf0.0035-s0; C=checkpoints/tree-v1/$M; D=data/tree-v1/datasets/$M
# 1. build the three sets (CPU, seconds) from both candidate files and the merged labels
python scripts/build_dataset.py configs/datasets/de_d2L_500.yaml configs/datasets/de_d2H_500.yaml \
    configs/datasets/de_d4H_500.yaml --config $C/run_config.yaml --labels-dir data/tree-v1-merged/labels \
    --pool runs/tree-v1/$M/calib/pilot_candidates.jsonl runs/tree-v1-ext/$M/calib/pilot_candidates.jsonl
# 2. the eval sets, if data/tree-v1/eval/v1/ is missing (docs/rl.md, Assets)
python scripts/make_eval_sets.py --config $C/run_config.yaml
# 3. check the sets and print their covariates (exit code 1 on a failed check)
python scripts/check_matched_sets.py $D/de_d2L_500.jsonl $D/de_d2H_500.jsonl $D/de_d4H_500.jsonl \
    --labels data/tree-v1-merged/labels/$M.parquet --eval-dir data/tree-v1/eval/v1 --config $C/run_config.yaml
# 4. on the GPU machine: preflight each set (no training)
for a in de_d2L_500 de_d2H_500 de_d4H_500; do python scripts/grpo.py --preflight --base $C --dataset $D/$a.jsonl; done
# 5. a short timing run, under its own sweep name so the main sweep's jobs.json and summary.csv stay clean
SWEEP_NAME=d-vs-e-timing SEEDS=0 bash experiments/d-vs-e/run_seed_order.sh rl.steps=20 rl.tag=timing
# 6. the 15 runs, seed by seed (GPUS, PER_GPU, SEEDS: see the script's header)
bash experiments/d-vs-e/run_seed_order.sh
#    to stop after the current seed: touch runs/tree-v1/rl_sweep/d-vs-e/STOP
# 7. the analysis
#    (the run folders: to download them, section "Experiments and figures" of the repo README)
python scripts/de_summary.py --jobs runs/tree-v1/rl_sweep/d-vs-e/jobs.json \
    --baseline-arms de_d2L_500 de_d2H_500 --treatment-arm de_d4H_500 --out-dir runs/tree-v1/rl_sweep/d-vs-e/de
```

On a rented machine, do this before step 4. Commit the code and copy it with its `.git`. Then each run records
its commit (`scripts/grpo.py` stops when it cannot read it). Copy the git-ignored inputs too: `$C/`, `$D/de_*` (with the
`.meta.json` files) and `data/tree-v1/eval/v1/` (or run step 2 there).

## Where output lands

- `runs/tree-v1/rl-pt-tree-mix-cf0.0035-s0-<spec>-G8-s<seed>/`: one directory per run (files: `scripts/grpo.py` header).
- `runs/tree-v1/rl_sweep/d-vs-e/`: `jobs.json`, `logs/<run>.log`, `summary.csv`, `curves.png` (rebuilt over
  all seeds after the last one), `seed_order.log` (UTC start and end of each seed).
- `runs/tree-v1/rl_sweep/d-vs-e/de/`: `de_summary.md`, `de_runs.csv`, `de_arms.csv`, `de_verdicts.csv`, `de_curves.png`.
