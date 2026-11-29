#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh" read-only
cd "$project_dir"
export CUDA_VISIBLE_DEVICES=
exec uv run --project "$uv_project" --frozen --offline --no-sync python "$run_dir/verify.py" "$@"
