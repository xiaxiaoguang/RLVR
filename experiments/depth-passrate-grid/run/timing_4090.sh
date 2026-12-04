#!/bin/bash
# Runs on the rented instance after scripts/remote_setup.sh. The timing run (experiments/depth-passrate-grid/README.md): 10 steps of
# E-mid (grid_d4H_mid_s0, the longest answers of the grid) with rl.gen_batch_size=32 and the grid's tests
# (E1-E4, D5 and cell at step 0 and at step 10). The run folder gives the seconds for each step, the seconds
# of an evaluation and the peak memory of the training and of the tests. Prints TIMING_DONE with the exit code.
set -uo pipefail
cd /root/RLVR
M=pt-tree-mix-cf0.0035-s0
date -u +"timing start %FT%TZ"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/grpo.py --config configs/rl/grid.yaml seed=0 "rl.base=checkpoints/tree-v1/$M" \
  "data.dataset=data/tree-v1/datasets/$M/grid_d4H_mid_s0.jsonl" rl.gen_batch_size=32 rl.steps=10 rl.tag=timing rl.save_final=false
rc=$?
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
date -u +"TIMING_DONE rc=$rc %FT%TZ"
