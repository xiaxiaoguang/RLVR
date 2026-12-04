#!/bin/bash
# Runs on the rented instance after scripts/remote_setup.sh and after the 15 final checkpoints of the 150-step
# D-vs-E runs were copied to runs/tree-v1/. Step 0 of the plan: scripts/score_files.py samples 8 answers for
# each problem. The base model answers all six files of data/tree-v1/step0/; each trained checkpoint answers
# the two files of its own training set (new problems and 200 training problems).
# Output: runs/tree-v1/step0/<base | set-sSEED>/. A finished output folder is skipped. Prints STEP0_DONE.
set -uo pipefail
cd /root/RLVR
PY=.venv/bin/python; M=pt-tree-mix-cf0.0035-s0; F=data/tree-v1/step0; O=runs/tree-v1/step0
date -u +"step0 start %FT%TZ"
fail=0
[ -e "$O/base/meta.json" ] || $PY scripts/score_files.py "checkpoints/tree-v1/$M" --out "$O/base" --batch-size 32 --files "$F"/*.jsonl || fail=1
for set in de_d2L_500 de_d2H_500 de_d4H_500; do
  for seed in 0 1 2 3 4; do
    [ -e "$O/$set-s$seed/meta.json" ] && continue
    $PY scripts/score_files.py "runs/tree-v1/rl-$M-$set-G8-s$seed-st150/ckpt/step-150" --out "$O/$set-s$seed" --batch-size 32 \
      --files "$F/${set}_new.jsonl" "$F/${set}_train200.jsonl" || fail=1
  done
done
date -u +"STEP0_DONE fail=$fail %FT%TZ"
