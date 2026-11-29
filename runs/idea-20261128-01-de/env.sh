#!/usr/bin/env bash
export PATH=$HOME/.local/bin:$PATH UV_CACHE_DIR=/work/users/lab_admin/uv-cache UV_LINK_MODE=hardlink UV_PYTHON_INSTALL_DIR=/work/users/lab_admin/uv-python
export HF_HOME=/data/users/lab_admin/migration/_cache/huggingface TORCH_HOME=/data/users/lab_admin/migration/_cache/torch PIP_CACHE_DIR=/data/users/lab_admin/migration/_cache/pip
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 UV_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 GIT_OPTIONAL_LOCKS=0 PYTORCH_CUDA_ALLOC_CONF=backend:native
unset VIRTUAL_ENV PYTHONOPTIMIZE
run_dir=$(cd "$(dirname "$BASH_SOURCE")" && pwd)
project_dir=$(cd "$run_dir/../.." && pwd)
uv_project=/work/users/lab_admin/envs/RLVR-rl1080
export PYTHONPATH="$run_dir/worktree"
export TMPDIR="$run_dir/tmp"
if [[ "$#" == 0 ]]; then
  mkdir -p "$HF_HOME" "$TORCH_HOME" "$PIP_CACHE_DIR" "$TMPDIR"
fi
