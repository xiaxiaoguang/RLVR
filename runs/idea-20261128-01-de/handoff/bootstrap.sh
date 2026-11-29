#!/usr/bin/env bash
# One-click setup on a new machine for the RLVR IDEA-20261128-01 D/E handoff.
#
# Stages (in order): clone -> download -> env -> place -> verify -> resume
#   bash bootstrap.sh                      # all stages (resume requires a sufficient GPU budget)
#   bash bootstrap.sh --until verify       # everything that needs no GPU
#   bash bootstrap.sh --only resume        # one stage (run this one under tmux/nohup/your scheduler)
#   bash bootstrap.sh --from place --until verify
#
# Configuration (environment variables or --name=value flags, e.g. --rlvr-root=/x):
#   RLVR_ROOT        code checkout of the branch                [default: $PWD/RLVR]
#   DATA_ROOT        bulky files: HF download in DATA_ROOT/hf, new checkpoints, test outputs
#                                                               [default: $PWD/rlvr-data]
#   ENV_ROOT         parent of the uv env ENV_ROOT/RLVR-rl1080  [default: $PWD/envs]
#   UV_CACHE_DIR     uv cache                                   [default: ENV_ROOT/uv-cache]
#   UV_PYTHON_INSTALL_DIR uv-managed Pythons                    [default: ENV_ROOT/uv-python]
#   HF_REPO          private HF model repo                      [default: EMLight2/rlvr-idea-20261128-01-de]
#   HF_REVISION      HF revision to download                   [default: a1a063031c55669d9b00bc3f3b550479866a3905]
#   REPO_URL         git remote                                 [default: git@github.com:xiaxiaoguang/RLVR.git]
#   BRANCH           git branch                                 [default: handoff/idea-20261128-01-de]
#   D_RESUME_STEP    D checkpoint to resume from                [default: 350]
#   E_RESUME_STEP    E checkpoint to resume from                [default: 300]
#   GPU_CAP_SECONDS  GPU-second cap for the resumed pair        [default: 79081 = what the original
#                    270,000 cap had left]. resume refuses to start if its forecast exceeds this.
#   RESUME_NAME      output name for the resumed run            [default: resume]
#   RESUME_SOURCE    checkpoints to continue from: formal, or the RESUME_NAME of an earlier interrupted
#                    resume (loads trainer_state.pt)            [default: formal]
#   ALLOW_ANY_GPU=1  allow GPUs other than GTX 1080 Ti (a protocol deviation; recorded in device.json)
#   CUDA_VISIBLE_DEVICES is respected (never widened); leave it unset to let resume pick two idle cards.
# Hugging Face login: an existing `hf auth login` (default token file) or HF_TOKEN. Never printed.
# Requires: bash, git (with access to REPO_URL), uv, sha256sum, nvidia-smi (resume only).
set -euo pipefail

STAGES=(clone download env place verify resume)
only="" from="" until=""
need_value() { [[ $# -ge 2 && -n "$2" ]] || { echo "$1 needs a value" >&2; exit 2; }; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --only) need_value "$@"; only=$2; shift 2 ;;
    --from) need_value "$@"; from=$2; shift 2 ;;
    --until) need_value "$@"; until=$2; shift 2 ;;
    --only=*) only=${1#*=}; shift ;; --from=*) from=${1#*=}; shift ;; --until=*) until=${1#*=}; shift ;;
    --rlvr-root=*) RLVR_ROOT=${1#*=}; shift ;; --data-root=*) DATA_ROOT=${1#*=}; shift ;;
    --env-root=*) ENV_ROOT=${1#*=}; shift ;; --hf-repo=*) HF_REPO=${1#*=}; shift ;;
    --hf-revision=*) HF_REVISION=${1#*=}; shift ;;
    --branch=*) BRANCH=${1#*=}; shift ;; --repo-url=*) REPO_URL=${1#*=}; shift ;;
    --d-resume-step=*) D_RESUME_STEP=${1#*=}; shift ;; --e-resume-step=*) E_RESUME_STEP=${1#*=}; shift ;;
    --gpu-cap-seconds=*) GPU_CAP_SECONDS=${1#*=}; shift ;;
    -h|--help) sed -n '2,35p' "$0"; exit 0 ;;
    *) echo "unknown argument $1 (see --help)" >&2; exit 2 ;;
  esac
done
for s in "$only" "$from" "$until"; do
  [[ -z "$s" || " ${STAGES[*]} " == *" $s "* ]] || { echo "unknown stage $s; stages: ${STAGES[*]}" >&2; exit 2; }
done
[[ -z "$only" || ( -z "$from" && -z "$until" ) ]] || { echo "--only cannot be combined with --from/--until" >&2; exit 2; }

abspath() { mkdir -p "$1" && (cd "$1" && pwd -P); }
RLVR_ROOT=${RLVR_ROOT:-$PWD/RLVR}
DATA_ROOT=$(abspath "${DATA_ROOT:-$PWD/rlvr-data}")
ENV_ROOT=$(abspath "${ENV_ROOT:-$PWD/envs}")
ENV_NAME=RLVR-rl1080
ENV_DIR=$ENV_ROOT/$ENV_NAME
HF_REPO=${HF_REPO:-EMLight2/rlvr-idea-20261128-01-de}
HF_REVISION=${HF_REVISION:-a1a063031c55669d9b00bc3f3b550479866a3905}
REPO_URL=${REPO_URL:-git@github.com:xiaxiaoguang/RLVR.git}
BRANCH=${BRANCH:-handoff/idea-20261128-01-de}
D_RESUME_STEP=${D_RESUME_STEP:-350}
E_RESUME_STEP=${E_RESUME_STEP:-300}
GPU_CAP_SECONDS=${GPU_CAP_SECONDS:-79081}
RESUME_NAME=${RESUME_NAME:-resume}
LOCK_SHA256=da9cbed8ab7ca6484c55505bdb4b4d7700efcc328330f823246870bc87f292b9
RUN_REL=runs/idea-20261128-01-de

export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=${UV_CACHE_DIR:-$ENV_ROOT/uv-cache}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$ENV_ROOT/uv-python}
export UV_LINK_MODE=${UV_LINK_MODE:-hardlink}
export HF_HOME=${HF_HOME:-$DATA_ROOT/cache/huggingface}
export TORCH_HOME=${TORCH_HOME:-$DATA_ROOT/cache/torch}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$DATA_ROOT/cache/pip}
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
unset VIRTUAL_ENV PYTHONOPTIMIZE PYTHONPATH
mkdir -p "$HF_HOME" "$TORCH_HOME" "$PIP_CACHE_DIR" "$DATA_ROOT/bootstrap-logs"
# Keep an existing HF login usable when HF_HOME points to a fresh cache directory.
if [[ -z "${HF_TOKEN:-}" && -z "${HF_TOKEN_PATH:-}" && ! -f "$HF_HOME/token" && -f "$HOME/.cache/huggingface/token" ]]; then
  export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
fi

H() { echo "$RLVR_ROOT/$RUN_REL/handoff"; }
envpy() { uv run --project "$ENV_DIR" --frozen --offline --no-sync python "$@"; }
log() { echo "[bootstrap $(date -u +%H:%M:%S)] $*"; }

stage_clone() {
  if [[ -d "$RLVR_ROOT/.git" || -f "$RLVR_ROOT/.git" ]]; then
    local cur; cur=$(git -C "$RLVR_ROOT" rev-parse --abbrev-ref HEAD)
    [[ "$cur" == "$BRANCH" ]] || { echo "$RLVR_ROOT is on $cur, not $BRANCH" >&2; exit 1; }
    git -C "$RLVR_ROOT" fetch origin "$BRANCH"
    if [[ -z "$(git -C "$RLVR_ROOT" status --porcelain --untracked-files=no)" ]]; then
      git -C "$RLVR_ROOT" merge --ff-only FETCH_HEAD
    else
      log "tracked changes in $RLVR_ROOT; not fast-forwarding"
    fi
  else
    git clone --branch "$BRANCH" --single-branch "$REPO_URL" "$RLVR_ROOT"
  fi
  RLVR_ROOT=$(cd "$RLVR_ROOT" && pwd -P)
  log "code $(git -C "$RLVR_ROOT" rev-parse HEAD) on $BRANCH in $RLVR_ROOT"
}

hf_cli() {
  if command -v hf >/dev/null 2>&1; then hf "$@"; else uv tool run --from "huggingface_hub==2.4.0" hf "$@"; fi
}

stage_download() {
  local dst=$DATA_ROOT/hf manifest; manifest=$(H)/MANIFEST.tsv
  mkdir -p "$dst"
  (unset HF_HUB_OFFLINE; hf_cli download "$HF_REPO" --repo-type model --revision "$HF_REVISION" --local-dir "$dst")
  cmp "$manifest" "$dst/MANIFEST.tsv" || { echo "HF MANIFEST.tsv differs from the branch copy" >&2; exit 1; }
  awk -F'\t' 'NR>1 {print $3 "  " $1}' "$manifest" > "$DATA_ROOT/bootstrap-logs/sha256.list"
  (cd "$dst" && sha256sum -c --quiet "$DATA_ROOT/bootstrap-logs/sha256.list")
  log "downloaded $HF_REPO@$HF_REVISION and checked $(($(wc -l < "$manifest") - 1)) files ($(awk -F'\t' 'NR>1{s+=$2} END{print s}' "$manifest") bytes) into $dst"
}

stage_env() {
  local src; src=$(H)/env
  mkdir -p "$ENV_DIR"
  echo "$LOCK_SHA256  $src/uv.lock" | sha256sum -c --quiet
  for f in pyproject.toml uv.lock .python-version; do
    if [[ -e "$ENV_DIR/$f" ]]; then
      cmp -s "$src/$f" "$ENV_DIR/$f" || { echo "$ENV_DIR/$f exists and differs; use another ENV_ROOT" >&2; exit 1; }
    else
      cp "$src/$f" "$ENV_DIR/$f"
    fi
  done
  uv --version
  uv sync --frozen --project "$ENV_DIR"
  mkdir -p "$(H)/verify"
  CUDA_VISIBLE_DEVICES="" envpy -c "import json, platform, subprocess, sys, torch, transformers
print(json.dumps({'env': sys.argv[1], 'uv': subprocess.check_output(['uv', '--version'], text=True).strip(),
  'python': platform.python_version(), 'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
  'transformers': transformers.__version__, 'uv_lock_sha256': sys.argv[2]}, indent=2))" \
    "$ENV_DIR" "$LOCK_SHA256" | tee "$(H)/verify/env.json"
}

stage_place() { envpy "$(H)/place.py" --rlvr-root "$RLVR_ROOT" --hf-dir "$DATA_ROOT/hf" ${RELINK:+--relink}; }

stage_verify() {
  CUDA_VISIBLE_DEVICES="" envpy "$(H)/verify_local.py" --scratch "$DATA_ROOT/handoff-tests" --env "$ENV_DIR" \
    ${SKIP_CPU_TEST:+--skip-cpu-test}
}

stage_resume() {
  local flags=()
  if [[ "${ALLOW_ANY_GPU:-0}" == 1 ]]; then flags+=(--allow-any-gpu); fi
  CUDA_VISIBLE_DEVICES="" envpy "$(H)/resume.py" forecast --d-step "$D_RESUME_STEP" --e-step "$E_RESUME_STEP" \
    > "$DATA_ROOT/bootstrap-logs/forecast.json"
  envpy "$(H)/resume.py" launch --d-step "$D_RESUME_STEP" --e-step "$E_RESUME_STEP" --cap-seconds "$GPU_CAP_SECONDS" \
    --data-root "$DATA_ROOT" --env "$ENV_DIR" --name "$RESUME_NAME" --source "${RESUME_SOURCE:-formal}" \
    "${flags[@]}"
}

current=""
trap 'log "stage ${current:-?} FAILED; log in $DATA_ROOT/bootstrap-logs/${current:-?}.log"' ERR
active=0
[[ -z "$from" && -z "$only" ]] && active=1
for s in "${STAGES[@]}"; do
  [[ "$s" == "$from" ]] && active=1
  run=$active
  [[ -n "$only" ]] && { [[ "$s" == "$only" ]] && run=1 || run=0; }
  if [[ $run == 1 ]]; then
    if [[ "$s" != clone ]]; then
      [[ -d "$RLVR_ROOT" ]] || { echo "RLVR_ROOT $RLVR_ROOT missing; run the clone stage" >&2; exit 1; }
      RLVR_ROOT=$(cd "$RLVR_ROOT" && pwd -P)
    fi
    current=$s
    log "stage $s (RLVR_ROOT=$RLVR_ROOT DATA_ROOT=$DATA_ROOT ENV_DIR=$ENV_DIR)"
    "stage_$s" 2>&1 | tee "$DATA_ROOT/bootstrap-logs/$s.log"   # pipefail + set -e: a failing stage stops here
    log "stage $s ok"
  fi
  [[ "$s" == "$until" ]] && break
done
log "done"
