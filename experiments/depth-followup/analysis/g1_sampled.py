"""G1 of README.md beside analysis/: the grid judged on sampled pass rates of the cell tests, not on greedy accuracy.

    .venv/bin/python experiments/depth-followup/analysis/g1_sampled.py --out <new folder> [--scores runs/tree-v1/cell_sampled]
        [--verify-weights]

Inputs:
  <scores>/<name>/pass_rates.parquet and meta.json, from scripts/score_files.py on data/tree-v1/eval/v1/cell.jsonl
      (run/queue_followup.sh, "score" lines): name "base" for the base model, "<arm>_s<seed>" for the final
      checkpoint of a grid run (d2H_mid_s3). 8 answers per problem at temperature 1.0 and 768 tokens; the pass rate
      p of a problem is n_correct / 8 (binary reward).
  The grid run folders runs/tree-v1/rl-pt-tree-mix-cf0.0035-s0-grid_*-G8-s<seed> (rlvr.analysis.run_folders): the
      signal groups of steps 1-100, round(signal_frac x prompts_per_step) summed over steps (as grid_analysis.py).
  --verify-weights: each meta.json's weights_sha256 must equal the SHA256 of the run's local ckpt/step-100 weights.

Measures (change from the base model to the run's final checkpoint, step 100):
  M1s    mean p on the arm's own cell test (200 problems; 100 for d2H_low and d4H_high)
  M1rs   mean over the three cell tests of the arm's depth of (mean p at the end - mean p of the base)
  M5s    M1s / signal groups;  M5rs  M1rs / signal groups
Sampling error (as z5_step_score.py does for the step score): for one arm and one test, sd = the standard deviation
  (ddof 1) of the per-problem p at the final checkpoint, taken in each run and combined over the arm's seeds as the
  root mean square; se = sd / sqrt(n). M1rs: sqrt(sum se_t^2) / 3 over its three tests. Two arms on different tests
  (D-mid against E-mid, band pairs): se = root mean square of the two arms' se. Per-signal measures divide se by the
  mean signal count of the arms compared. The start (the base model) is treated as fixed, as in the grid.
The rule for "better": rlvr.analysis.judge (seeds 0-2 candidate, seeds 3 and 4 confirm).
Comparisons (README.md, G1): 1. d2H_mid against d4H_mid on M5s (primary) and M1s; 2. each arm against its start on
  M1s and M1rs; 3. the band pairs d2H_<b> against d4H_<b> on M5rs, and the Z1 points (M1rs per 1,000 signal groups).
Outputs in --out: report.md, values.csv (one row per run and measure), comparisons.csv, base.csv (the base model's
mean p per cell test).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rlvr.analysis import BANDS, ROOT, arm_of, depth_of, judge, run_folders, summary  # noqa: E402
from rlvr.io import read_jsonl  # noqa: E402

ARMS = [f"d{d}H_{b}" for d in (2, 4) for b in BANDS]


def load_p(folder: Path) -> dict[str, float]:
    df = pd.read_parquet(folder / "pass_rates.parquet")
    assert (df.k == 8).all() and df.pid.is_unique, f"{folder}: k != 8 or a pid twice"
    return dict(zip(df.pid, df.p_hat))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scores", default=str(ROOT / "runs/tree-v1/cell_sampled"))
    ap.add_argument("--verify-weights", action="store_true")
    a = ap.parse_args()
    sc = Path(a.scores)
    cells: dict[str, list[str]] = {}
    for r in read_jsonl(ROOT / "data/tree-v1/eval/v1/cell.jsonl"):
        cells.setdefault(r["grid_cell"], []).append(r["pid"])
    base = load_p(sc / "base")
    assert set(base) == {p for v in cells.values() for p in v}, "base: not all cell problems scored"
    base_mean = {c: float(np.mean([base[p] for p in v])) for c, v in cells.items()}

    runs: dict[str, dict[int, dict]] = {}  # arm -> seed -> {"p": {cell: mean}, "sd": {cell: sd}, "signals": n}
    for f in run_folders("grid"):
        s = summary(f)
        arm, seed = arm_of(s["dataset"]), s["seed"]
        d = sc / f"{arm}_s{seed}"
        meta = json.loads((d / "meta.json").read_text())
        if a.verify_weights:
            w = hashlib.sha256((f / "ckpt/step-100/model.safetensors").read_bytes()).hexdigest()
            assert w == meta["weights_sha256"], f"{d}: weights differ from {f}"
        p = load_p(d)
        m = read_jsonl(f / "metrics.jsonl")
        runs.setdefault(arm, {})[seed] = {
            "p": {c: float(np.mean([p[q] for q in v])) for c, v in cells.items()},
            "sd": {c: float(np.std([p[q] for q in v], ddof=1)) for c, v in cells.items()},
            "signals": sum(round(x["signal_frac"] * s["prompts_per_step"]) for x in m if x["step"] <= 100)}
    missing = [x for x in ARMS if len(runs.get(x, {})) != 5]
    assert not missing, f"arms without 5 scored seeds: {missing}"

    def row_cells(arm: str) -> list[str]:
        return [f"d{depth_of(arm)}H_{b}" for b in BANDS]

    def value(arm: str, seed: int, measure: str) -> float:
        r = runs[arm][seed]
        if measure in ("M1s", "M5s"):
            v = r["p"][arm] - base_mean[arm]
        else:
            v = float(np.mean([r["p"][c] - base_mean[c] for c in row_cells(arm)]))
        return v / r["signals"] if measure in ("M5s", "M5rs") else v

    def se_gain(arm: str, measure: str) -> float:
        def se_t(c):
            return np.sqrt(np.mean([runs[arm][s]["sd"][c] ** 2 for s in runs[arm]])) / np.sqrt(len(cells[c]))
        return float(se_t(arm) if measure in ("M1s", "M5s") else np.sqrt(sum(se_t(c) ** 2 for c in row_cells(arm))) / 3)

    def mean_signals(*arms: str) -> float:
        return float(np.mean([runs[x][s]["signals"] for x in arms for s in runs[x]]))

    measures = ("M1s", "M1rs", "M5s", "M5rs")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "values.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "seed", "measure", "value", "signals"])
        for arm in ARMS:
            for s in sorted(runs[arm]):
                for m in measures:
                    w.writerow([arm, s, m, value(arm, s, m), runs[arm][s]["signals"]])
    with (out / "base.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cell", "n", "base_mean_p"])
        for c in ARMS:
            w.writerow([c, len(cells[c]), base_mean[c]])

    comps = []

    def compare(name: str, x: str, y: str | None, m: str) -> None:
        xs = {s: value(x, s, m) for s in runs[x]}
        if y is None:  # against the start
            se = se_gain(x, m) / (mean_signals(x) if m in ("M5s", "M5rs") else 1)
            j = judge(xs, 0.0, se)
        else:
            ys = {s: value(y, s, m) for s in runs[y]}
            se = np.sqrt((se_gain(x, m) ** 2 + se_gain(y, m) ** 2) / 2)
            se = float(se / (mean_signals(x, y) if m in ("M5s", "M5rs") else 1))
            j = judge(xs, ys, se)
        comps.append({"comparison": name, "x": x, "y": y or "start", "measure": m,
                      "mean_x": float(np.mean(list(xs.values()))), **j})

    compare("1 primary", "d2H_mid", "d4H_mid", "M5s")
    compare("1 secondary", "d2H_mid", "d4H_mid", "M1s")
    for arm in ARMS:
        for m in ("M1s", "M1rs"):
            compare("2 against start", arm, None, m)
    for b in BANDS:
        compare("3 band pair", f"d2H_{b}", f"d4H_{b}", "M5rs")
    keys = ["comparison", "x", "y", "measure", "mean_x", "diff", "noise", "se", "all_seeds", "verdict"]
    with (out / "comparisons.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(comps)

    def f3(v, k=1.0):
        return "" if v is None else f"{v * k:+.4f}"

    md = ["# G1: sampled pass rates on the cell tests", "",
          "Base model, mean sampled pass rate per cell test: "
          + ", ".join(f"{c} {base_mean[c]:.3f} (n={len(cells[c])})" for c in ARMS), "",
          "| arm | M1s | M1rs | signal groups | M5s (per 1k) | M5rs (per 1k) |", "|---|---|---|---|---|---|"]
    for arm in ARMS:
        mv = {m: float(np.mean([value(arm, s, m) for s in runs[arm]])) for m in measures}
        md.append(f"| {arm} | {mv['M1s']:+.3f} | {mv['M1rs']:+.3f} | {mean_signals(arm):.0f} | "
                  f"{mv['M5s'] * 1000:+.4f} | {mv['M5rs'] * 1000:+.4f} |")
    md += ["", "Means over 5 seeds. Per 1k = per 1,000 signal groups.", "",
           "| comparison | x | y | measure | diff | noise | se | verdict | all seeds |", "|---|---|---|---|---|---|---|---|---|"]
    for c in comps:
        k = 1000 if c["measure"] in ("M5s", "M5rs") else 1
        md.append(f"| {c['comparison']} | {c['x']} | {c['y']} | {c['measure']}{' (per 1k)' if k > 1 else ''} | "
                  f"{f3(c['diff'], k)} | {f3(c['noise'], k)} | {f3(c['se'], k)} | {c['verdict']} | {c['all_seeds']} |")
    (out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
