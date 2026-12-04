#!/bin/bash
# Runs on the instance in /root/RLVR. Scores the base model and every final checkpoint of the grid and A/C runs on
# the new test sets D3 and D4 (data/tree-v1/eval/v1/), one worker per GPU, with scripts/eval_ckpt.py.
# Output: runs/tree-v1/eval_d34/<run name or base>/ (eval.jsonl, steps.parquet, log). End marker /root/eval_d34.exit.
set -uo pipefail
cd /root/RLVR
OUT=runs/tree-v1/eval_d34
mkdir -p "$OUT"
{ echo "base checkpoints/tree-v1/pt-tree-mix-cf0.0035-s0"
  for c in runs/tree-v1/rl-*-G8-s?/ckpt/step-*; do r=${c#runs/tree-v1/}; echo "${r%%/*} $c"; done; } > "$OUT/list.txt"
wc -l < "$OUT/list.txt"
worker() {
  local g=$1 i=0 name ck
  while read -r name ck; do
    if [ $((i % 4)) -eq "$g" ] && [ ! -e "$OUT/$name/eval.jsonl" ]; then
      CUDA_VISIBLE_DEVICES=$g .venv/bin/python scripts/eval_ckpt.py "$ck" --out "$OUT/$name" --sets D3,D4 \
        > "$OUT/$name.log" 2>&1
      echo "$(date -u +%FT%TZ) gpu $g $name rc=$?" >> "$OUT/done.log"
    fi
    i=$((i + 1))
  done < "$OUT/list.txt"
}
for g in 0 1 2 3; do worker $g & done
wait
echo "$(date -u +%FT%TZ) all done" >> "$OUT/done.log"
