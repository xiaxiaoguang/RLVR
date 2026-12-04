"""Make the problem files of the grid of depth and pass rate (six arms: depth 2 or 4 x low, middle or high p).

    python scripts/make_grid_sets.py --out <new, empty folder>

The six cells are group H, not skippable, both label sources, banded on the first label p_hat (32 samples):
d2H_low, d2H_mid, d2H_high, d4H_low, d4H_mid, d4H_high (depth 2 or 4; BANDS below). Rows are the candidate
row plus the label columns of a dataset file made by scripts/build_dataset.py (no `cell` column; the second
label is null where the problem has none). Outputs, all under --out:

  eval/cell.jsonl     the cell test: N_TEST problems held back from each cell at random, with a string
                      field grid_cell. No training set contains them. Belongs in <data>/eval/<version>/,
                      where scripts/grpo.py reads it as rl.probe_set=cell.
  datasets/grid_<cell>_s<seed>.jsonl
                      d2H_mid, d4H_mid (seeds 0-4): the two middle sets, trimmed to a common mix of the second
                      label p_hat_relabel: over ten bins of width 0.1, bin b gets c_b = min(count in d2H_mid,
                      count in d4H_mid) of the problems left after the hold-back, drawn at random within the
                      bin. Both sets have N = sum(c_b) problems and the same histogram. Each seed is an
                      independent draw (seeds overlap).
                      d2H_high, d4H_low (seeds 0-4): N problems drawn at random from the cell's remaining ones.
  datasets/grid_<cell>.jsonl
                      d2H_low, d4H_high: all remaining problems of the cell; every seed of the arm uses it.
  meta.json           inputs (with the label file's SHA256), seeds, bands, N, c_b by bin, counts per file
  report.md           one row per file: n, counts by input length and by source, mean and std of both labels,
                      mean n_ops, mean token length of prompt and reference answer, unique function combinations
                      (computed with scripts/check_matched_sets.py::set_report)

Random draws: the hold-back uses np.random.default_rng(SEED_TEST) over the cells in order; the set of a cell
and seed uses np.random.default_rng([seed, cell index]), which also shuffles its rows. The script checks its
output before it exits (check() below) and fails with an AssertionError if a check fails.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from build_dataset import LABEL_COLS  # noqa: E402
from check_matched_sets import set_report  # noqa: E402
from rlvr.config import load_config, load_yaml, resolve, task_and_splits  # noqa: E402
from rlvr.gate import RELABEL_COLS  # noqa: E402
from rlvr.io import read_jsonl, write_jsonl  # noqa: E402

MODEL_ID = "pt-tree-mix-cf0.0035-s0"
BASE_CONFIG = f"checkpoints/tree-v1/{MODEL_ID}/run_config.yaml"
LABELS = f"data/tree-v1-merged/labels/{MODEL_ID}.parquet"
POOLS = [f"runs/tree-v1/{MODEL_ID}/calib/pilot_candidates.jsonl",
         f"runs/tree-v1-ext/{MODEL_ID}/calib/pilot_candidates.jsonl"]
BANDS = {"low": (0.03, 0.2, "(lo, hi]"), "mid": (0.3, 0.7, "[lo, hi]"), "high": (0.8, 0.97, "(lo, hi]")}
CELLS = [f"d{d}H_{b}" for d in (2, 4) for b in BANDS]
N_TEST = {"d2H_low": 100, "d4H_high": 100}  # others: 200
SEEDS = {"d2H_mid": range(5), "d4H_mid": range(5), "d2H_high": range(5), "d4H_low": range(5)}  # others: one set
SEED_TEST = 0
EDGES = np.arange(0, 1.1, 0.1)
ROW_COLS = LABEL_COLS[1:] + list(RELABEL_COLS.values()) + ["source", "skippable"]
REPORT_COLS = ["n", "by_str_len", "by_source", "mean_p_hat", "std_p_hat", "mean_p_hat_relabel",
               "std_p_hat_relabel", "mean_n_ops", "mean_prompt_tokens", "mean_target_tokens", "unique_combos"]


def in_band(p: pd.Series, band: str) -> pd.Series:
    lo, hi, _ = BANDS[band]
    return p.between(lo, hi) if band == "mid" else (p > lo) & (p <= hi)


def bins(p: pd.Series) -> pd.Series:
    return pd.cut(p, EDGES, include_lowest=True, labels=False)


def check(out: Path, labels: pd.DataFrame, eval_pids: set, files: dict[str, str]) -> None:
    """files: {file name under out: cell name}. Reads the written files back."""
    lab = labels.set_index("pid")
    test = read_jsonl(out / "eval" / "cell.jsonl")
    test_pids = {r["pid"] for r in test}
    assert len(test_pids) == len(test), "cell.jsonl has a pid twice"
    assert not test_pids & eval_pids, "cell.jsonl shares a pid with the eval dir"
    groups = [("eval/cell.jsonl", r["grid_cell"], r) for r in test]
    hists = {}
    for name, cell in files.items():
        rows = read_jsonl(out / name)
        pids = [r["pid"] for r in rows]
        assert len(set(pids)) == len(pids), f"{name}: a pid twice"
        assert not set(pids) & test_pids, f"{name}: shares a pid with cell.jsonl"
        assert not set(pids) & eval_pids, f"{name}: shares a pid with the eval dir"
        groups += [(name, cell, r) for r in rows]
        if cell.endswith("_mid"):
            hists[name] = bins(lab.p_hat_relabel.reindex(pids)).value_counts().sort_index().to_dict()
    for name, cell, r in groups:
        p = lab.loc[r["pid"]]
        ok = (r["depth"] == p.depth == int(cell[1]) and r["group"] == p.group == "H" and not p.skippable
              and r["p_hat"] == p.p_hat and in_band(pd.Series([p.p_hat]), cell.split("_")[1]).item())
        assert ok, f"{name}: {r['pid']} does not belong to {cell}"
    for s in SEEDS["d2H_mid"]:
        a, b = hists[f"datasets/grid_d2H_mid_s{s}.jsonl"], hists[f"datasets/grid_d4H_mid_s{s}.jsonl"]
        assert a == b, f"seed {s}: middle sets differ in the second-label histogram: {a} vs {b}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder; must not exist or be empty")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")

    base = load_yaml(resolve(BASE_CONFIG))
    eval_dir = Path(base["paths"]["data"]) / "eval" / base["eval"]["version"]
    # The script's own cell.jsonl, once moved into the eval dir, is not checked against itself.
    eval_files = [f for f in sorted(resolve(eval_dir).glob("*.jsonl")) if f.name != "cell.jsonl"]
    eval_pids = {r["pid"] for f in eval_files for r in read_jsonl(f)}
    labels = pd.read_parquet(resolve(LABELS))
    pool = {r["pid"]: r for p in POOLS for r in read_jsonl(resolve(p))}

    def rows_of(frame: pd.DataFrame, **extra) -> list[dict]:
        return [{**pool[r["pid"]], **{c: (None if pd.isna(r[c]) else r[c]) for c in ROW_COLS}, **extra}
                for r in frame.to_dict("records")]

    elig = labels[(labels.group == "H") & ~labels.skippable]
    cells = {c: elig[(elig.depth == int(c[1])) & in_band(elig.p_hat, c.split("_")[1])] for c in CELLS}

    rng = np.random.default_rng(SEED_TEST)
    test, rest = [], {}
    for c in CELLS:
        take = rng.choice(len(cells[c]), size=N_TEST.get(c, 200), replace=False)
        test += rows_of(cells[c].iloc[take], grid_cell=c)
        rest[c] = cells[c].drop(cells[c].index[take])
    write_jsonl(out / "eval" / "cell.jsonl", test)

    mid_bins = {c: bins(rest[c].p_hat_relabel) for c in ("d2H_mid", "d4H_mid")}
    count = {c: b.value_counts().reindex(range(10), fill_value=0) for c, b in mid_bins.items()}
    c_b = np.minimum(count["d2H_mid"], count["d4H_mid"])
    n = int(c_b.sum())

    files: dict[str, str] = {}
    for ci, c in enumerate(CELLS):
        for seed in SEEDS.get(c, [0]):
            g = np.random.default_rng([seed, ci])
            sub = rest[c]
            if c in mid_bins:
                take = np.concatenate([g.choice(np.flatnonzero(mid_bins[c].to_numpy() == b), size=k, replace=False)
                                       for b, k in c_b.items()])
            elif c in SEEDS:
                take = g.choice(len(sub), size=n, replace=False)
            else:
                take = np.arange(len(sub))
            name = f"datasets/grid_{c}_s{seed}.jsonl" if c in SEEDS else f"datasets/grid_{c}.jsonl"
            write_jsonl(out / name, rows_of(sub.iloc[g.permutation(take)]))
            files[name] = c

    check(out, labels, eval_pids, files)

    task, _ = task_and_splits(load_config(BASE_CONFIG))
    frames = {"eval/cell.jsonl": pd.DataFrame(test), **{f: pd.DataFrame(read_jsonl(out / f)) for f in files}}
    reports = {f: set_report(fr, labels, task) for f, fr in frames.items()}
    meta = {"inputs": {"labels": LABELS, "labels_sha256": hashlib.sha256(resolve(LABELS).read_bytes()).hexdigest(),
                       "pools": POOLS, "base_config": BASE_CONFIG, "eval_dir_checked": str(eval_dir),
                       "eval_files_checked": [f.name for f in eval_files]},
            "seed_test": SEED_TEST, "seeds": {c: list(SEEDS.get(c, [0])) for c in CELLS},
            "bands": {b: {"p_hat": f"{lo} .. {hi}", "interval": iv} for b, (lo, hi, iv) in BANDS.items()},
            "group": "H", "skippable": False,
            "supply": {c: len(cells[c]) for c in CELLS},
            "n_test": {c: N_TEST.get(c, 200) for c in CELLS},
            "N": n,
            "relabel_bins": [{"bin": f"{EDGES[b]:.1f}-{EDGES[b + 1]:.1f}", "d2H_mid": int(count["d2H_mid"][b]),
                              "d4H_mid": int(count["d4H_mid"][b]), "c_b": int(c_b[b])} for b in range(10)],
            "files": {f: {"n": r["n"], "by_str_len": r["by_str_len"], "by_source": r.get("by_source")}
                      for f, r in reports.items()}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")

    def fmt(v):
        if isinstance(v, dict):
            return " ".join(f"{k}:{x}" for k, x in v.items())
        if isinstance(v, float):
            return "-" if np.isnan(v) else f"{v:.3f}"
        return str(v)

    md = [f"# Grid sets ({LABELS}, N = {n})", "", "| file | " + " | ".join(REPORT_COLS) + " |",
          "|---|" + "---|" * len(REPORT_COLS)]
    md += [f"| {f} | " + " | ".join(fmt(r.get(k, "")) for k in REPORT_COLS) + " |" for f, r in reports.items()]
    (out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nN = {n}; checks passed; wrote {len(files) + 1} problem files to {out}")


if __name__ == "__main__":
    main()
