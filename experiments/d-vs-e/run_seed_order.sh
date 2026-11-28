#!/usr/bin/env bash
# Run the D-vs-E GRPO runs in seed order: all three arms get seed 0 before any arm gets seed 1
# (experiments/d-vs-e/README.md). Each seed is one scripts/rl_sweep.py call; runs that already have a
# summary.json are skipped, so running the script again continues where it stopped.
#
#   bash experiments/d-vs-e/run_seed_order.sh                                   # 5 seeds x 3 arms
#   SWEEP_NAME=d-vs-e-timing SEEDS=0 bash experiments/d-vs-e/run_seed_order.sh rl.steps=20 rl.tag=timing
#
# Arguments: key=value overrides, passed to every run. Environment:
#   SEEDS       seeds in order (default "0 1 2 3 4")
#   GPUS        GPU ids (default "0");  PER_GPU  runs per GPU at a time (default 1)
#   SWEEP_NAME  rl_sweep --name (default d-vs-e); output in runs/tree-v1/rl_sweep/$SWEEP_NAME/
#   STOP_FILE   checked before each seed; if it exists, no further seed starts
#               (default runs/tree-v1/rl_sweep/$SWEEP_NAME/STOP)
#   LOG         a line with a UTC time at each seed's start and end
#               (default runs/tree-v1/rl_sweep/$SWEEP_NAME/seed_order.log)
#   PY          python interpreter (default python)
# A failed run does not stop later seeds; the exit code is 1 if any seed's sweep or the final summary failed.
# After the last seed, rl_sweep --summarize-only over all of SEEDS rebuilds summary.csv and jobs.json.
set -euo pipefail
cd "$(dirname "$0")/../.."

SEEDS=${SEEDS:-0 1 2 3 4}
GPUS=${GPUS:-0}
PER_GPU=${PER_GPU:-1}
SWEEP_NAME=${SWEEP_NAME:-d-vs-e}
STOP_FILE=${STOP_FILE:-runs/tree-v1/rl_sweep/$SWEEP_NAME/STOP}
LOG=${LOG:-runs/tree-v1/rl_sweep/$SWEEP_NAME/seed_order.log}
PY=${PY:-python}
MODEL=checkpoints/tree-v1/pt-tree-mix-cf0.0035-s0
D=data/tree-v1/datasets/pt-tree-mix-cf0.0035-s0
DATASETS=("$D/de_d2L_500.jsonl" "$D/de_d2H_500.jsonl" "$D/de_d4H_500.jsonl")

for a in "$@"; do
  [[ $a == *=* ]] || { echo "not a key=value override: $a" >&2; exit 2; }
done
for f in "${DATASETS[@]}"; do
  [ -f "$f" ] || { echo "missing dataset $f (experiments/d-vs-e/README.md, step 1)" >&2; exit 2; }
done
mkdir -p "$(dirname "$LOG")"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

status=0
log "start: seeds $SEEDS, gpus $GPUS x $PER_GPU, sweep $SWEEP_NAME, overrides: $*"
for seed in $SEEDS; do
  if [ -e "$STOP_FILE" ]; then
    log "stop file $STOP_FILE exists; not starting seed $seed"
    break
  fi
  log "seed $seed start"
  # shellcheck disable=SC2086  # GPUS is a list
  if "$PY" scripts/rl_sweep.py --name "$SWEEP_NAME" --models "$MODEL" --datasets "${DATASETS[@]}" \
      --seeds "$seed" --gpus $GPUS --per-gpu "$PER_GPU" "$@"; then
    log "seed $seed end: ok"
  else
    log "seed $seed end: FAILED (see runs/tree-v1/rl_sweep/$SWEEP_NAME/logs/)"
    status=1
  fi
done
# shellcheck disable=SC2086  # SEEDS is a list
if ! "$PY" scripts/rl_sweep.py --name "$SWEEP_NAME" --models "$MODEL" --datasets "${DATASETS[@]}" \
    --seeds $SEEDS --gpus $GPUS --summarize-only "$@"; then
  status=1
fi
log "end: exit $status"
exit $status
