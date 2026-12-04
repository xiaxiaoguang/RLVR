#!/bin/bash
# Runs on the rented instance, in /root/RLVR. A list of GRPO runs as one queue, taken by one worker per GPU, one
# run per GPU at a time. Used by experiments/depth-passrate-grid/ and experiments/sampler-ac/ (their run/queue_*.txt).
#   bash scripts/queue_runs.sh <sweep name> <number of GPUs> <queue file> [key=value ...]
#   e.g. bash scripts/queue_runs.sh grid 4 experiments/depth-passrate-grid/run/queue_grid_seeds01234.txt rl.gen_batch_size=32
# The queue file has one line per run: "<seed> <dataset file stem>", the stem of a file in
# data/tree-v1/datasets/pt-tree-mix-cf0.0035-s0/ (made by scripts/make_grid_sets.py). It is copied to
# runs/tree-v1/rl_sweep/<sweep name>/queue.txt only if that file does not exist yet: a second start with the same
# sweep name continues the queue in queue.txt (edit that file to change the queue). Each run is
#   scripts/grpo.py --overwrite --config configs/rl/grid.yaml seed=S rl.base=... data.dataset=... [key=value ...]
# A run with a summary.json is skipped; --overwrite restarts a run that crashed (folder without summary.json).
# The skip test builds the run folder name as grpo.py does (rl-<model>-<stem>-G8-s<seed>), so an override of
# rl.group_size or rl.tag breaks it. Do not start a second copy while one runs: it would restart unfinished runs.
# A file runs/tree-v1/rl_sweep/<sweep name>/STOP stops new runs from starting.
set -uo pipefail
cd /root/RLVR
[ $# -ge 3 ] || { echo "usage: $0 <sweep name> <number of GPUs> <queue file> [key=value ...]" >&2; exit 2; }
NAME=$1; NGPU=$2; QUEUE=$3; shift 3
EXTRA=("$@")
PY=.venv/bin/python
M=pt-tree-mix-cf0.0035-s0; C=checkpoints/tree-v1/$M; D=data/tree-v1/datasets/$M
OUT=runs/tree-v1/rl_sweep/$NAME
mkdir -p "$OUT/logs"
log() { echo "$(date -u +%FT%TZ) $*" >> "$OUT/queue.log"; }
if [ -e "$OUT/queue.txt" ]; then
  cmp -s "$QUEUE" "$OUT/queue.txt" || { echo "$OUT/queue.txt exists and differs from $QUEUE; continuing $OUT/queue.txt" >&2
                                        log "queue.txt differs from $QUEUE; continuing queue.txt"; }
else
  cp "$QUEUE" "$OUT/queue.txt" || exit 1
fi
echo 0 > "$OUT/queue.next"
worker() {
  local gpu=$1 n line seed stem run rc
  while true; do
    [ -e "$OUT/STOP" ] && { log "gpu $gpu: STOP file, no new run"; return; }
    exec 9>"$OUT/queue.lock"; flock 9
    n=$(cat "$OUT/queue.next"); echo $((n + 1)) > "$OUT/queue.next"
    flock -u 9
    line=$(sed -n "$((n + 1))p" "$OUT/queue.txt")
    [ -n "$line" ] || return
    seed=${line% *}; stem=${line#* }
    run=rl-$M-$stem-G8-s$seed
    if [ -e "runs/tree-v1/$run/summary.json" ]; then log "gpu $gpu skip $run (finished)"; continue; fi
    log "gpu $gpu start $run"
    CUDA_VISIBLE_DEVICES=$gpu $PY scripts/grpo.py --overwrite --config configs/rl/grid.yaml "seed=$seed" "rl.base=$C" \
      "data.dataset=$D/$stem.jsonl" ${EXTRA[@]+"${EXTRA[@]}"} > "$OUT/logs/$run.log" 2>&1
    rc=$?
    log "gpu $gpu end $run rc=$rc"
  done
}
log "queue start: $NAME, $NGPU GPUs, $QUEUE, overrides: ${EXTRA[*]-}"
for ((g = 0; g < NGPU; g++)); do worker "$g" & done
wait
log "queue end"
