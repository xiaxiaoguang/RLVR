#!/bin/bash
# Runs on the rented instance, in /root/RLVR, after the code (with .git), the base checkpoint, the eval sets,
# the grid sets and the step 0 files were copied there. Builds the Python environment from the repo's lock
# file, then checks the inputs: clean git checkout, SHA256 of the copied files against /root/expected.sha256
# (made on the user's machine), the GPUs, and a preflight of one grid run.
# Stops at the first failure. Prints SETUP_OK at the end.
set -euo pipefail
cd /root/RLVR
date -u +"setup start %FT%TZ"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
command -v git >/dev/null || { echo "git missing"; exit 1; }
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d .venv ] || uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -q -r requirements.lock.txt
uv pip install --python .venv/bin/python -q -e . --no-deps
PY=.venv/bin/python
git status --short --untracked-files=no | tee /root/git_status.txt
[ ! -s /root/git_status.txt ] || { echo "tracked files changed"; exit 1; }
git log --oneline -1
sha256sum -c --quiet /root/expected.sha256
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, [(torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())])"
M=pt-tree-mix-cf0.0035-s0
CUDA_VISIBLE_DEVICES=0 $PY scripts/grpo.py --preflight --config configs/rl/grid.yaml "rl.base=checkpoints/tree-v1/$M" \
  "data.dataset=data/tree-v1/datasets/$M/grid_d4H_mid_s0.jsonl" | command grep -E 'status|precision|gpu"|n_problems'
date -u +"SETUP_OK %FT%TZ"
