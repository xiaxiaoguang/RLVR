"""Make the problem files for the check "did a model learn its 500 answers, or the type of problem?".

    python scripts/make_step0_files.py --out <new, empty folder>

For each D-vs-E training set (de_d2L_500, de_d2H_500, de_d4H_500) it writes two files:

  <set>_new.jsonl       every problem that was eligible for the set but is not in it: same depth and
                        group, second label (p_hat_relabel) in the set's p_range, not skippable.
                        Rows: the candidate row plus its label columns, as in a dataset file.
  <set>_train200.jsonl  200 problems of the set, drawn (seed 0) with the same shares of input lengths
                        (str_len) as <set>_new.jsonl, so the two files differ in "seen in training" only.

and meta.json with the inputs and the counts by input length. The cell and the range come from the
set's spec in configs/datasets/. A later step samples a model's answers on these files; keep them out
of data/*/eval/ (scripts/grpo.py refuses a training set that shares a problem with a file there).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rlvr.config import load_yaml, resolve  # noqa: E402
from rlvr.io import read_jsonl, write_jsonl  # noqa: E402

SETS = ["de_d2L_500", "de_d2H_500", "de_d4H_500"]
MODEL_ID = "pt-tree-mix-cf0.0035-s0"
LABELS = f"data/tree-v1-merged/labels/{MODEL_ID}.parquet"
POOLS = [f"runs/tree-v1/{MODEL_ID}/calib/pilot_candidates.jsonl",
         f"runs/tree-v1-ext/{MODEL_ID}/calib/pilot_candidates.jsonl"]
DATASETS = f"data/tree-v1/datasets/{MODEL_ID}"
N_TRAIN = 200
SEED = 0


def quotas(counts: pd.Series, n: int) -> dict[int, int]:
    """Split n over the keys of counts in proportion to them (largest remainders get the rest)."""
    exact = counts / counts.sum() * n
    q = np.floor(exact).astype(int)
    for key in (exact - q).sort_values(ascending=False).index[: n - q.sum()]:
        q[key] += 1
    return {int(k): int(v) for k, v in q.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder; must not exist or be empty")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")

    labels = pd.read_parquet(resolve(LABELS))
    pool = {r["pid"]: r for p in POOLS for r in read_jsonl(resolve(p))}
    rng = np.random.default_rng(SEED)
    meta = {"labels": LABELS, "pools": POOLS, "datasets": DATASETS, "n_train": N_TRAIN, "seed": SEED, "sets": {}}

    for name in SETS:
        spec = load_yaml(resolve(f"configs/datasets/{name}.yaml"))
        (cell,) = spec["cells"]
        lo, hi = cell["p_range"]
        assert spec["p_label"] == "relabel" and spec["exclude_skippable"]
        train = read_jsonl(resolve(f"{DATASETS}/{name}.jsonl"))
        train_pids = {r["pid"] for r in train}

        elig = labels[(labels.depth == cell["depth"]) & (labels.group == cell["group"])
                      & labels.p_hat_relabel.between(lo, hi) & ~labels.skippable]
        assert train_pids <= set(elig.pid), f"{name}: training problems outside the eligible set"
        new = elig[~elig.pid.isin(train_pids)]
        label_cols = [c for c in train[0] if c not in pool[train[0]["pid"]] and c != "cell"]
        new_rows = [{**pool[r["pid"]], **{c: r[c] for c in label_cols}} for r in new.to_dict("records")]

        quota = quotas(new.str_len.value_counts(), N_TRAIN)
        frame = pd.DataFrame({"str_len": [r["str_len"] for r in train]})
        keep = sorted(i for length, k in sorted(quota.items())
                      for i in rng.choice(frame.index[frame.str_len == length], size=k, replace=False))
        train_rows = [train[i] for i in keep]

        write_jsonl(out / f"{name}_new.jsonl", new_rows)
        write_jsonl(out / f"{name}_train200.jsonl", train_rows)
        meta["sets"][name] = {
            "depth": cell["depth"], "group": cell["group"], "p_range": [lo, hi],
            "n_eligible": len(elig), "n_in_training_set": len(train), "n_new": len(new_rows),
            "new_by_str_len": {int(k): int(v) for k, v in new.str_len.value_counts().sort_index().items()},
            "train200_by_str_len": dict(sorted(quota.items())),
        }
        print(name, json.dumps(meta["sets"][name]))
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")


if __name__ == "__main__":
    main()
