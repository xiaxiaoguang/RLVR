#!/bin/bash
# Runs on the user's machine, from the repo root, after the code archive is unpacked on the instance. Copies the
# checkpoints that the "score" lines of the queue need (G1), in queue order, to the same paths under /root/RLVR on the
# instance. After each copy it compares the SHA256 of model.safetensors on both sides and, if equal, writes the empty
# file .uploaded in the remote checkpoint folder; run/queue_followup.sh waits for that file. A failed copy prints
# FAIL and gets no .uploaded (its score line then skips after 120 min; copy it again by hand and add the line again).
#   bash experiments/depth-followup/run/push_ckpts.sh <ssh port> <host> [parallel copies, default 2] [queue file]
# Prints one line per checkpoint (ok / FAIL) and PUSH_DONE at the end. Deletes nothing.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 1
[ $# -ge 2 ] || { echo "usage: $0 <ssh port> <host> [parallel] [queue file]" >&2; exit 2; }
export PORT=$1 HOST=$2
PAR=${3:-2}
QUEUE=${4:-experiments/depth-followup/run/queue_followup.txt}
push_one() {
  local ck=$1 ssh="ssh -p $PORT -o StrictHostKeyChecking=accept-new" want got
  $ssh "root@$HOST" "mkdir -p '/root/RLVR/$ck'" || { echo "FAIL $ck (mkdir)"; return; }
  timeout 3600 rsync -a --partial -e "$ssh" "$ck/" "root@$HOST:/root/RLVR/$ck/" || { echo "FAIL $ck (rsync)"; return; }
  want=$(sha256sum "$ck/model.safetensors" | awk '{print $1}')
  got=$($ssh "root@$HOST" "sha256sum '/root/RLVR/$ck/model.safetensors'" | awk '{print $1}')
  if [ -n "$want" ] && [ "$want" = "$got" ]; then
    $ssh "root@$HOST" "touch '/root/RLVR/$ck/.uploaded'" && echo "$(date -u +%FT%TZ) ok $ck"
  else
    echo "$(date -u +%FT%TZ) FAIL $ck (sha256 $want vs $got)"
  fi
}
export -f push_one
awk '$1 == "score" && $3 ~ /^runs\// {print $3}' "$QUEUE" | xargs -P "$PAR" -I{} bash -c 'push_one "$1"' _ {}
echo "PUSH_DONE $(date -u +%FT%TZ)"
