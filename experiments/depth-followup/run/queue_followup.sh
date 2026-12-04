#!/bin/bash
# The follow-up experiments' queue (README.md beside run/): one worker per GPU takes the next line of a queue file,
# one job per GPU at a time. Like scripts/queue_runs.sh, but a line may carry its own overrides (G6 needs
# rl.reward=partial and rl.tag=partial on some lines only), a training job also scores its final checkpoint on D3
# and D4, and a line may be a sampled scoring job (G1).
#   bash experiments/depth-followup/run/queue_followup.sh <sweep name> <number of GPUs> <queue file> [key=value ...]
#   e.g. bash experiments/depth-followup/run/queue_followup.sh followup 4 experiments/depth-followup/run/queue_followup.txt rl.gen_batch_size=32
# Queue lines (blank lines and lines starting with # are skipped):
#   train <seed> <dataset stem> [key=value ...]
#       scripts/grpo.py --overwrite --config configs/rl/grid.yaml seed=S rl.base=<base> data.dataset=<D>/<stem>.jsonl
#       paths.runs=$RUNS [global key=value ...] [line key=value ...]; then, if it ended with rc 0, scripts/eval_ckpt.py
#       on its final checkpoint --sets D3,D4 --out $RUNS/eval_d34/<run name> (as the grid's run/eval_d34.sh).
#       Skipped if $RUNS/<run name>/summary.json exists; the D3/D4 part is skipped if its eval.jsonl exists.
#   score <name> <checkpoint dir>
#       scripts/score_files.py <checkpoint dir> --out $RUNS/cell_sampled/<name> --batch-size 32
#       --files data/tree-v1/eval/v1/cell.jsonl: 8 answers per problem at the checkpoint's temperature (G1).
#       Waits (up to 120 min) for <checkpoint dir>/.uploaded, which the upload writes after each checkpoint's copy
#       (the base checkpoint comes with the code archive and is not waited for). Skipped if the output's meta.json
#       exists.
# The run name is rl-<model>-<stem>-G8-s<seed>[-<tag>], with the tag taken from an rl.tag=<tag> override if present.
# Environment: RUNS (default runs/tree-v1), the root of runs and outputs; PY (default .venv/bin/python);
# DEVICE (default cuda; cpu for a local dry run: then CUDA_VISIBLE_DEVICES is left alone); CELL (default
# data/tree-v1/eval/v1/cell.jsonl) and D34_SETS (default D3,D4): smaller values only for a local dry run.
# Logs: $RUNS/rl_sweep/<sweep name>/queue.log (one line per start and end) and logs/<job>.log.
# A file $RUNS/rl_sweep/<sweep name>/STOP stops new jobs from starting. The queue file is copied to
# $RUNS/rl_sweep/<sweep name>/queue.txt only if that file does not exist yet; a second start with the same name
# continues queue.txt from its first line (finished jobs are skipped). Do not start a second copy while one runs.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 1
[ $# -ge 3 ] || { echo "usage: $0 <sweep name> <number of GPUs> <queue file> [key=value ...]" >&2; exit 2; }
NAME=$1; NGPU=$2; QUEUE=$3; shift 3
EXTRA=("$@")
PY=${PY:-.venv/bin/python}
RUNS=${RUNS:-runs/tree-v1}
DEVICE=${DEVICE:-cuda}
CELL=${CELL:-data/tree-v1/eval/v1/cell.jsonl}
D34_SETS=${D34_SETS:-D3,D4}
M=pt-tree-mix-cf0.0035-s0; C=checkpoints/tree-v1/$M; D=data/tree-v1/datasets/$M
OUT=$RUNS/rl_sweep/$NAME
mkdir -p "$OUT/logs" "$RUNS/eval_d34" "$RUNS/cell_sampled"
log() { echo "$(date -u +%FT%TZ) $*" >> "$OUT/queue.log"; }
if [ -e "$OUT/queue.txt" ]; then
  cmp -s "$QUEUE" "$OUT/queue.txt" || log "queue.txt differs from $QUEUE; continuing queue.txt"
else
  cp "$QUEUE" "$OUT/queue.txt" || exit 1
fi
echo 0 > "$OUT/queue.next"

train() {  # gpu seed stem [key=value ...]
  local gpu=$1 seed=$2 stem=$3 tag="" o run rc
  shift 3
  for o in ${EXTRA[@]+"${EXTRA[@]}"} "$@"; do [[ $o == rl.tag=* ]] && tag=${o#rl.tag=}; done
  run=rl-$M-$stem-G8-s$seed${tag:+-$tag}
  if [ -e "$RUNS/$run/summary.json" ]; then
    log "gpu $gpu skip train $run (finished)"
  else
    log "gpu $gpu start train $run"
    $PY scripts/grpo.py --overwrite --device "$DEVICE" --config configs/rl/grid.yaml "seed=$seed" "rl.base=$C" \
      "data.dataset=$D/$stem.jsonl" "paths.runs=$RUNS" ${EXTRA[@]+"${EXTRA[@]}"} "$@" > "$OUT/logs/$run.log" 2>&1
    rc=$?
    log "gpu $gpu end train $run rc=$rc"
    [ $rc -eq 0 ] || return
  fi
  if [ ! -e "$RUNS/eval_d34/$run/eval.jsonl" ]; then
    log "gpu $gpu start d34 $run"
    $PY scripts/eval_ckpt.py "$RUNS/$run/ckpt/step-$(steps_of "$RUNS/$run")" --device "$DEVICE" \
      --out "$RUNS/eval_d34/$run" --sets "$D34_SETS" > "$RUNS/eval_d34/$run.log" 2>&1
    log "gpu $gpu end d34 $run rc=$?"
  fi
}

steps_of() {  # the last step of a finished run, from its summary.json
  $PY -c "import json, sys; print(json.load(open(sys.argv[1] + '/summary.json'))['steps'])" "$1"
}

score() {  # gpu name ckpt
  local gpu=$1 name=$2 ck=$3 waited=0 rc
  if [ -e "$RUNS/cell_sampled/$name/meta.json" ]; then log "gpu $gpu skip score $name (finished)"; return; fi
  while [ "$ck" != "$C" ] && [ ! -e "$ck/.uploaded" ]; do
    [ $waited -ge 7200 ] && { log "gpu $gpu score $name: no $ck/.uploaded after 120 min, skipped"; return; }
    [ $waited -eq 0 ] && log "gpu $gpu score $name: waiting for $ck/.uploaded"
    sleep 30; waited=$((waited + 30))
  done
  log "gpu $gpu start score $name"
  $PY scripts/score_files.py "$ck" --device "$DEVICE" --out "$RUNS/cell_sampled/$name" --batch-size 32 \
    --files "$CELL" > "$OUT/logs/score_$name.log" 2>&1
  rc=$?
  log "gpu $gpu end score $name rc=$rc"
}

worker() {
  local gpu=$1 n line kind
  [ "$DEVICE" = cuda ] && export CUDA_VISIBLE_DEVICES=$gpu
  while true; do
    [ -e "$OUT/STOP" ] && { log "gpu $gpu: STOP file, no new job"; return; }
    exec 9>"$OUT/queue.lock"; flock 9
    n=$(cat "$OUT/queue.next"); echo $((n + 1)) > "$OUT/queue.next"
    flock -u 9
    [ "$n" -lt "$(awk 'END { print NR }' "$OUT/queue.txt")" ] || return
    line=$(sed -n "$((n + 1))p" "$OUT/queue.txt")
    [[ -z ${line// } || $line == \#* ]] && continue
    read -r -a f <<< "$line"
    kind=${f[0]}
    case $kind in
      train) train "$gpu" "${f[@]:1}" ;;
      score) score "$gpu" "${f[1]}" "${f[2]}" ;;
      *) log "gpu $gpu: unknown line '$line'" ;;
    esac
  done
}

log "queue start: $NAME, $NGPU GPUs, $QUEUE, RUNS=$RUNS, overrides: ${EXTRA[*]-}"
for ((g = 0; g < NGPU; g++)); do worker "$g" & done
wait
log "queue end"
