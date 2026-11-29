#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$project_dir"
if [[ "$#" != 0 ]]; then
  echo 'Use SMOKE=1 for the bounded two-card smoke. The scheduler owns the formal launch.' >&2
  exit 2
fi
mode=formal
if [[ "${SMOKE:-0}" == 1 ]]; then mode=smoke; fi
exec uv run --project "$uv_project" --frozen --offline --no-sync python "$run_dir/supervise.py" "$mode"
