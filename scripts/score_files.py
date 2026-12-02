"""Sample a checkpoint's answers on problem files and record the pass rate of each problem.

    python scripts/score_files.py checkpoints/tree-v1/pt-tree-mix-cf0.0035-s0 --out runs/tree-v1/step0/base \
        --files data/tree-v1/step0/*.jsonl
    python scripts/score_files.py runs/tree-v1/rl-...-st150/ckpt/step-150 --out runs/tree-v1/step0/d4H-s1 \
        --files data/tree-v1/step0/de_d4H_500_new.jsonl data/tree-v1/step0/de_d4H_500_train200.jsonl

Each problem gets --k answers (default: the checkpoint's rl.group_size) at the checkpoint's rl.temperature
and rl.max_new_tokens, so the answers are sampled as in a training step. The problem files are any
jsonl files of problems (e.g. from scripts/make_step0_files.py); they need not be eval sets.

Output (the run stops if <out> has files, or if the git commit is unknown):
  <out>/pass_rates.parquet   one row per (file, problem): the columns of rlvr.evaluate.label_pass_rates
                             (pid, depth, group, str_len, n_correct, k, p_hat, ...) plus `file` (the file's stem)
  <out>/meta.json            checkpoint, weights sha256, git commit, k, temperature, max_new_tokens, seed, files
and prints n and the mean pass rate of each file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from rlvr.config import git_commit, load_config, resolve  # noqa: E402
from rlvr.evaluate import label_pass_rates  # noqa: E402
from rlvr.io import load_problems  # noqa: E402
from rlvr.model import checkpoint_ids, load_model  # noqa: E402
from rlvr.task import make_task  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", help="checkpoint dir")
    ap.add_argument("--files", nargs="+", required=True, help="problem files (jsonl)")
    ap.add_argument("--out", required=True, help="output directory; must not exist or be empty")
    ap.add_argument("--k", type=int, default=None, help="answers per problem (default: rl.group_size)")
    ap.add_argument("--batch-size", type=int, default=64, help="problems per generate() batch (x k sequences)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = resolve(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    commit = git_commit()
    if commit == "unknown":
        raise SystemExit("git commit unknown (no .git, or no git)")
    files = [resolve(f) for f in a.files]
    stems = [f.stem for f in files]
    if len(set(stems)) != len(stems):
        raise SystemExit("two files have the same name")

    ckpt = resolve(a.ckpt)
    model_id = checkpoint_ids(ckpt)[0]
    cfg = load_config(ckpt / "run_config.yaml")
    rc = cfg["rl"]
    k = a.k or rc["group_size"]
    task = make_task(cfg["task"])
    torch.manual_seed(a.seed)
    model, tok = load_model(ckpt, a.device)

    frames = []
    for f, stem in zip(files, stems):
        df = label_pass_rates(model, tok, task, load_problems(task, f), k, rc["temperature"], a.batch_size,
                              rc["max_new_tokens"], model_id)
        df.insert(0, "file", stem)
        frames.append(df)
        print(f"{model_id}  {stem}: n={len(df)}  mean p_hat={df.p_hat.mean():.4f}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(out / "pass_rates.parquet")
    meta = {"ckpt": a.ckpt, "model_id": model_id,
            "weights_sha256": hashlib.sha256((ckpt / "model.safetensors").read_bytes()).hexdigest(),
            "git_commit": commit, "k": k, "temperature": rc["temperature"],
            "max_new_tokens": rc["max_new_tokens"], "seed": a.seed, "batch_size": a.batch_size,
            "files": [str(f) for f in a.files]}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")


if __name__ == "__main__":
    main()
