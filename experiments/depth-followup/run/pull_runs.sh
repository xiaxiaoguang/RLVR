#!/bin/bash
# Runs on the user's machine while the queue runs. Every 5 minutes it copies the follow-up outputs from the instance
# into <dest> (a scratch folder, not runs/tree-v1/), so that only the last runs remain to copy when the queue ends:
# the run folders rl-*-fu_*-G8-s* and rl-*-partial (with their checkpoints), their D3/D4 scores and logs in
# eval_d34/, cell_sampled/ (G1), and rl_sweep/<sweep>/. It stops after the copy that follows "queue end" in the remote
# queue.log, or after 8 hours. rsync updates files that changed since the last pass (a checkpoint caught while being
# written is copied again). Check the copy against a SHA256 list made on the instance before moving it into
# runs/tree-v1/ with mv -n. Deletes nothing.
#   bash experiments/depth-followup/run/pull_runs.sh <ssh port> <host> <dest> [sweep name, default followup]
set -uo pipefail
[ $# -ge 3 ] || { echo "usage: $0 <ssh port> <host> <dest> [sweep]" >&2; exit 2; }
PORT=$1; HOST=$2; DEST=$3; SWEEP=${4:-followup}
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new"
mkdir -p "$DEST" || exit 1
pull() {
  timeout 3600 rsync -a --partial -e "$SSH" \
    --include='rl-*-fu_*-G8-s*/***' --include='rl-*-partial/***' \
    --include='eval_d34/' --include='eval_d34/rl-*-fu_*' --include='eval_d34/rl-*-fu_*/***' \
    --include='eval_d34/rl-*-partial' --include='eval_d34/rl-*-partial.log' --include='eval_d34/rl-*-partial/***' \
    --include='cell_sampled/***' --include='rl_sweep/' --include="rl_sweep/$SWEEP/***" --exclude='*' \
    "root@$HOST:/root/RLVR/runs/tree-v1/" "$DEST/"
  echo "$(date -u +%FT%TZ) pull rc=$? $(du -sh "$DEST" | awk '{print $1}')"
}
end=$((SECONDS + 8 * 3600))
while [ $SECONDS -lt $end ]; do
  done_flag=$($SSH "root@$HOST" "grep -c 'queue end' /root/RLVR/runs/tree-v1/rl_sweep/$SWEEP/queue.log 2>/dev/null")
  pull
  [ "${done_flag:-0}" -ge 1 ] && { echo "PULL_DONE $(date -u +%FT%TZ)"; exit 0; }
  sleep 300
done
echo "PULL_TIMEOUT $(date -u +%FT%TZ)"
