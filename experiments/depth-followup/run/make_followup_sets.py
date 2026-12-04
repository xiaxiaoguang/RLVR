"""Make the training sets of the follow-up experiments G5 and G2 (README.md of experiments/depth-followup/).

    .venv/bin/python experiments/depth-followup/run/make_followup_sets.py --out <new, empty folder>

G5, new seeds of the two middle arms: datasets/fu_d2H_mid_s{5,6,7}.jsonl and datasets/fu_d4H_mid_s{5,6,7}.jsonl.
  Drawn exactly as scripts/make_grid_sets.py draws grid_d2H_mid_s<seed> and grid_d4H_mid_s<seed>: the same labels,
  pools, bands and hold-back (cell test), the same common second-label mix c_b, and the same random stream
  np.random.default_rng([seed, cell index]) with the new seeds 5, 6 and 7. The script imports its constants and
  functions from make_grid_sets.py and proves that it repeats that method: it rebuilds cell.jsonl and the ten middle
  sets of seeds 0-4 and requires them to equal, byte for byte, the files in data/tree-v1/eval/v1/ and
  data/tree-v1/datasets/pt-tree-mix-cf0.0035-s0/. Each seed draws its own set; seeds overlap (E-mid has only 1,160
  problems left after the hold-back, so two E-mid seeds share about 1,000 of 1,068 problems).
  The prefix fu_ (not grid_) keeps the new runs out of the grid's analysis scripts, which read every
  rl-...-grid_*-G8-s<seed> folder.

G2, the mixed set: datasets/fu_mix_mid_s{0,1,2}.jsonl. Seed s takes half of grid_d2H_mid_s<s> and half of
  grid_d4H_mid_s<s> (the grid files, read from --grid-dir): in each second-label bin b (width 0.1), the first
  floor(c_b / 2) rows of each file in file order (the grid files are already in random order), and the odd problem
  of an odd bin goes to depth 2 and depth 4 in turn (first odd bin: depth 2). So the mixed set has N = 1,068
  problems, 534 of each depth, and the same second-label histogram c_b as both middle sets. Its rows are then put in
  random order with np.random.default_rng([seed, 100]).

Checks before exit (AssertionError if one fails): make_grid_sets.check() on the rebuilt cell test, the rebuilt
seeds 0-4 and the G5 sets (no pid twice in a file, no pid of cell.jsonl or of any other file of the eval folder,
each row in its cell and band, equal second-label histograms of the two middle sets for seeds 0-4); for seeds 5-7
the same histogram check; for each mixed set: 534 rows of depth 2 from grid_d2H_mid_s<s>, 534 of depth 4 from
grid_d4H_mid_s<s>, the histogram c_b, no pid twice, no pid of any file of the eval folder (D3, D4 and cell.jsonl
included, as scripts/grpo.py checks).

Outputs under --out: datasets/fu_*.jsonl (the 9 new sets), meta.json (inputs with SHA256, seeds, c_b, overlaps of
each new set with the grid sets of the same arm), report.md (scripts/check_matched_sets.py::set_report per new set).
The rebuilt grid files go to --out/rebuilt/ (only for the byte check; do not move them).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import make_grid_sets as mg  # noqa: E402
from check_matched_sets import set_report  # noqa: E402
from rlvr.config import load_config, load_yaml, resolve, task_and_splits  # noqa: E402
from rlvr.io import read_jsonl, write_jsonl  # noqa: E402

G5_SEEDS = (5, 6, 7)
G2_SEEDS = (0, 1, 2)
MID = ("d2H_mid", "d4H_mid")
GRID_DIR = f"data/tree-v1/datasets/{mg.MODEL_ID}"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder; must not exist or be empty")
    ap.add_argument("--grid-dir", default=GRID_DIR, help="folder of the grid sets (byte check, G2 source)")
    a = ap.parse_args()
    out, grid_dir = Path(a.out), resolve(a.grid_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")

    base = load_yaml(resolve(mg.BASE_CONFIG))
    eval_dir = resolve(Path(base["paths"]["data"]) / "eval" / base["eval"]["version"])
    eval_files = [f for f in sorted(eval_dir.glob("*.jsonl")) if f.name != "cell.jsonl"]
    eval_pids = {r["pid"] for f in eval_files for r in read_jsonl(f)}
    labels = pd.read_parquet(resolve(mg.LABELS))
    pool = {r["pid"]: r for p in mg.POOLS for r in read_jsonl(resolve(p))}

    def rows_of(frame: pd.DataFrame, **extra) -> list[dict]:  # as in make_grid_sets.main
        return [{**pool[r["pid"]], **{c: (None if pd.isna(r[c]) else r[c]) for c in mg.ROW_COLS}, **extra}
                for r in frame.to_dict("records")]

    # The hold-back and the middle cells, as make_grid_sets.main computes them.
    elig = labels[(labels.group == "H") & ~labels.skippable]
    cells = {c: elig[(elig.depth == int(c[1])) & mg.in_band(elig.p_hat, c.split("_")[1])] for c in mg.CELLS}
    rng = np.random.default_rng(mg.SEED_TEST)
    test, rest = [], {}
    for c in mg.CELLS:
        take = rng.choice(len(cells[c]), size=mg.N_TEST.get(c, 200), replace=False)
        test += rows_of(cells[c].iloc[take], grid_cell=c)
        rest[c] = cells[c].drop(cells[c].index[take])
    rb = out / "rebuilt"
    write_jsonl(rb / "eval" / "cell.jsonl", test)
    mid_bins = {c: mg.bins(rest[c].p_hat_relabel) for c in MID}
    count = {c: b.value_counts().reindex(range(10), fill_value=0) for c, b in mid_bins.items()}
    c_b = np.minimum(count["d2H_mid"], count["d4H_mid"])
    n = int(c_b.sum())

    def mid_set(c: str, seed: int) -> list[dict]:
        g = np.random.default_rng([seed, mg.CELLS.index(c)])
        take = np.concatenate([g.choice(np.flatnonzero(mid_bins[c].to_numpy() == b), size=k, replace=False)
                               for b, k in c_b.items()])
        return rows_of(rest[c].iloc[g.permutation(take)])

    files_rb, files_new = {}, {}
    for c in MID:
        for seed in mg.SEEDS[c]:
            name = f"datasets/grid_{c}_s{seed}.jsonl"
            write_jsonl(rb / name, mid_set(c, seed))
            files_rb[name] = c
        for seed in G5_SEEDS:
            name = f"datasets/fu_{c}_s{seed}.jsonl"
            write_jsonl(out / name, mid_set(c, seed))
            files_new[name] = c

    # 1. Same method: the rebuilt cell test and seeds 0-4 equal the files in use, byte for byte.
    assert (rb / "eval/cell.jsonl").read_bytes() == (eval_dir / "cell.jsonl").read_bytes(), "cell.jsonl differs"
    for name in files_rb:
        assert (rb / name).read_bytes() == (grid_dir / Path(name).name).read_bytes(), f"{name} differs"
    # 2. make_grid_sets.check on the rebuilt files plus the G5 sets (it reads cell.jsonl from <out>/eval/).
    for name in files_new:
        (rb / name).write_bytes((out / name).read_bytes())
    mg.check(rb, labels, eval_pids, {**files_rb, **files_new})
    for name in files_new:
        (rb / name).unlink()
    lab = labels.set_index("pid")
    hist = {}
    for name in files_new:
        pids = [r["pid"] for r in read_jsonl(out / name)]
        hist[name] = mg.bins(lab.p_hat_relabel.reindex(pids)).value_counts().reindex(range(10), fill_value=0)
        assert len(pids) == n
    for seed in G5_SEEDS:
        a2, a4 = hist[f"datasets/fu_d2H_mid_s{seed}.jsonl"], hist[f"datasets/fu_d4H_mid_s{seed}.jsonl"]
        assert (a2 == a4).all() and (a2 == c_b).all(), f"seed {seed}: histograms differ"

    # 3. G2: the mixed sets.
    test_pids = {r["pid"] for r in test}
    all_eval = eval_pids | test_pids
    for seed in G2_SEEDS:
        src = {c: read_jsonl(grid_dir / f"grid_{c}_s{seed}.jsonl") for c in MID}
        b_of = {c: mg.bins(lab.p_hat_relabel.reindex([r["pid"] for r in src[c]])).to_numpy() for c in MID}
        picked, odd = [], 0
        for b, k in c_b.items():
            k2 = k4 = k // 2
            if k % 2:
                k2, k4 = (k2 + 1, k4) if odd % 2 == 0 else (k2, k4 + 1)
                odd += 1
            for c, kk in (("d2H_mid", k2), ("d4H_mid", k4)):
                idx = np.flatnonzero(b_of[c] == b)[:kk]
                assert len(idx) == kk, f"seed {seed} {c} bin {b}: {len(idx)} < {kk}"
                picked += [src[c][i] for i in idx]
        order = np.random.default_rng([seed, 100]).permutation(len(picked))
        rows = [picked[i] for i in order]
        name = f"datasets/fu_mix_mid_s{seed}.jsonl"
        write_jsonl(out / name, rows)
        files_new[name] = "mix"
        back = read_jsonl(out / name)
        pids = [r["pid"] for r in back]
        assert len(set(pids)) == len(pids) == n, f"{name}: size or duplicate"
        assert not set(pids) & all_eval, f"{name}: shares a pid with the eval folder"
        d2 = {r["pid"] for r in src["d2H_mid"]}
        d4 = {r["pid"] for r in src["d4H_mid"]}
        assert sum(r["depth"] == 2 and r["pid"] in d2 for r in back) == n // 2, f"{name}: depth-2 half"
        assert sum(r["depth"] == 4 and r["pid"] in d4 for r in back) == n // 2, f"{name}: depth-4 half"
        h = mg.bins(lab.p_hat_relabel.reindex(pids)).value_counts().reindex(range(10), fill_value=0)
        assert (h == c_b).all(), f"{name}: histogram differs from c_b"
    for name in files_new:  # every new set against every eval file, as grpo.py checks
        pids = {r["pid"] for r in read_jsonl(out / name)}
        assert not pids & all_eval, f"{name}: shares a pid with the eval folder"

    # Overlap of each new set with the grid sets of the same arm (seeds 0-4), and between new seeds.
    grid_pids = {c: {s: {r["pid"] for r in read_jsonl(grid_dir / f"grid_{c}_s{s}.jsonl")} for s in range(5)}
                 for c in MID}
    overlap = {}
    for name, c in files_new.items():
        pids = {r["pid"] for r in read_jsonl(out / name)}
        if c == "mix":
            overlap[name] = {f"grid_{m}_s{s}": len(pids & grid_pids[m][s]) for m in MID for s in range(5)}
        else:
            overlap[name] = {f"grid_{c}_s{s}": len(pids & grid_pids[c][s]) for s in range(5)}
            overlap[name].update({Path(o).stem: len(pids & {r["pid"] for r in read_jsonl(out / o)})
                                  for o, oc in files_new.items() if oc == c and o != name})

    task, _ = task_and_splits(load_config(mg.BASE_CONFIG))
    reports = {f: set_report(pd.DataFrame(read_jsonl(out / f)), labels, task) for f in files_new}
    meta = {"script": "experiments/depth-followup/run/make_followup_sets.py",
            "inputs": {"labels": mg.LABELS, "labels_sha256": sha(resolve(mg.LABELS)), "pools": mg.POOLS,
                       "base_config": mg.BASE_CONFIG, "eval_dir_checked": str(eval_dir.relative_to(ROOT)),
                       "eval_files_checked": [f.name for f in eval_files] + ["cell.jsonl"],
                       "grid_sets_sha256": {f"grid_{c}_s{s}.jsonl": sha(grid_dir / f"grid_{c}_s{s}.jsonl")
                                            for c in MID for s in range(5)}},
            "method_check": "rebuilt cell.jsonl and grid_{d2H,d4H}_mid_s0-4 equal the files in use byte for byte",
            "g5_seeds": list(G5_SEEDS), "g2_seeds": list(G2_SEEDS), "N": n,
            "c_b": {f"{mg.EDGES[b]:.1f}-{mg.EDGES[b + 1]:.1f}": int(c_b[b]) for b in range(10)},
            "files": {f: {"n": r["n"], "by_str_len": r["by_str_len"], "sha256": sha(out / f)}
                      for f, r in reports.items()},
            "overlap": overlap}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")

    def fmt(v):
        if isinstance(v, dict):
            return " ".join(f"{k}:{x}" for k, x in v.items())
        if isinstance(v, float):
            return "-" if np.isnan(v) else f"{v:.3f}"
        return str(v)

    cols = mg.REPORT_COLS + ["by_depth"]
    md = [f"# Follow-up sets ({mg.LABELS}, N = {n})", "", "| file | " + " | ".join(cols) + " |",
          "|---|" + "---|" * len(cols)]
    md += [f"| {f} | " + " | ".join(fmt(r.get(k, "")) for k in cols) + " |" for f, r in reports.items()]
    md += ["", "Overlap with the grid sets of the same arm (and between new seeds):", ""]
    md += [f"- {f}: " + ", ".join(f"{k} {v}" for k, v in o.items()) for f, o in overlap.items()]
    (out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nN = {n}; method check and set checks passed; wrote {len(files_new)} sets to {out / 'datasets'}")


if __name__ == "__main__":
    main()
