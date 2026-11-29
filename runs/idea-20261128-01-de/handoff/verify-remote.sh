#!/usr/bin/env bash
# Live check: the handoff branch exists on the git remote, and the private HF repo matches MANIFEST.tsv
# (sizes + sha256 of every row; small files are downloaded and hashed). Exit 0 only if everything matches.
#
#   bash runs/idea-20261128-01-de/handoff/verify-remote.sh
#   HF_REPO=... BRANCH=... REPO_URL=... HF_PYTHON=/path/to/python bash .../verify-remote.sh
#
# Uses the existing Hugging Face login (HF_TOKEN, or the token file of the default location
# $HOME/.cache/huggingface/token, also when HF_HOME points elsewhere). Never prints the token.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HF_REPO=${HF_REPO:-EMLight2/rlvr-idea-20261128-01-de}
BRANCH=${BRANCH:-handoff/idea-20261128-01-de}
REPO_URL=${REPO_URL:-git@github.com:xiaxiaoguang/RLVR.git}

# Network checks: do not inherit offline switches from a training shell.
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE
if [[ -z "${HF_TOKEN:-}" && -z "${HF_TOKEN_PATH:-}" ]]; then
  if [[ -n "${HF_HOME:-}" && ! -f "$HF_HOME/token" && -f "$HOME/.cache/huggingface/token" ]]; then
    export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"   # keep the existing login when HF_HOME moved
  fi
fi

has_hub() { [[ -x "$1" ]] && "$1" -I -c 'import huggingface_hub' >/dev/null 2>&1; }
py=""
for cand in "${HF_PYTHON:-}" \
            "$(command -v hf >/dev/null 2>&1 && head -1 "$(command -v hf)" | sed -n 's/^#!//p')" \
            "$(command -v python3 || true)"; do
  if [[ -n "$cand" ]] && has_hub "$cand"; then py=$cand; break; fi
done
if [[ -z "$py" ]]; then
  echo "verify-remote: no Python with huggingface_hub found; set HF_PYTHON (e.g. the RLVR-rl1080 env python)" >&2
  exit 2
fi
exec "$py" -I "$here/verify_remote.py" --manifest "$here/MANIFEST.tsv" --repo "$HF_REPO" \
  --git-remote "$REPO_URL" --branch "$BRANCH"
