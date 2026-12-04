"""Shared helpers for the analysis of the grid of depth and pass rate and of A against C.

Used by experiments/depth-passrate-grid/analysis/ and experiments/sampler-ac/analysis/. Holds what more than one
analysis script needs: the paths, the arm names, the test sets, the rule for "better" (judge, judge_late), the
list of run folders, and one plot style so that every figure colors an arm the same way.

The rule for "better" (one comparison, one measure, one step):
  noise   standard deviation over seeds (ddof 1), pooled over the two arms
  pass    |difference of means| > 2 noise and > 2 se (se: the sampling error of the test, given by the caller)
  verdict on seeds 0-2: "candidate" if it passes. judge() confirms with seeds 3 and 4 in both arms ("result" if
          their sign agrees, else "not confirmed by seeds 3-4"); judge_late() confirms with the seeds above 2 that
          both arms have (A and C have seeds 0 to 3). Fewer than 2 seeds in an arm: no verdict.
y may be a constant (an arm against its start).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from rlvr.config import ROOT
from rlvr.io import read_jsonl

MODEL = "pt-tree-mix-cf0.0035-s0"
EVAL = ROOT / "data/tree-v1/eval/v1"
RUNS = ROOT / "runs/tree-v1"
BANDS = ("low", "mid", "high")


def arm_of(dataset: str) -> str:
    """Grid dataset name -> arm: grid_d4H_mid_s3 -> d4H_mid."""
    return re.sub(r"_s\d+$", "", dataset.removeprefix("grid_"))


def arm_name(dataset: str) -> str:
    """Any dataset name -> arm: ac_A_pool -> A, grid_d2H_low -> d2H_low."""
    return dataset.removeprefix("ac_").removesuffix("_pool") if dataset.startswith("ac_") else arm_of(dataset)


def depth_of(arm: str) -> int:
    """Training depth of a grid arm (d2H_mid -> 2)."""
    return int(arm[1])


def run_folders(kind: str = "grid") -> list[Path]:
    """The finished runs of the plan (no tag): kind "grid", "ac" or "all"."""
    pat = {"grid": r"-grid_.*-s\d+$", "ac": r"-ac_.*_pool-G8-s\d+$", "all": r"-(grid|ac)_.*-s\d+$"}[kind]
    return sorted(p for p in RUNS.glob(f"rl-{MODEL}-*_*-G8-s*")
                  if re.search(pat, p.name) and (p / "summary.json").exists())


def summary(folder: Path) -> dict:
    return json.loads((folder / "summary.json").read_text())


def load_tests() -> dict[str, list]:
    """Test name -> list of (eval_set, pid): cell:<arm>, E2:d<K>, D5 and E2d5+D5."""
    tests: dict[str, list] = {}
    for r in read_jsonl(EVAL / "cell.jsonl"):
        tests.setdefault(f"cell:{r['grid_cell']}", []).append(("cell", r["pid"]))
    for r in read_jsonl(EVAL / "E2.jsonl"):
        tests.setdefault(f"E2:d{r['depth']}", []).append(("E2", r["pid"]))
    tests["D5"] = [("D5", r["pid"]) for r in read_jsonl(EVAL / "D5.jsonl")]
    tests["E2d5+D5"] = tests["E2:d5"] + tests["D5"]
    return tests


def judge(x: dict[int, float], y: dict[int, float] | float, se: float) -> dict:
    """x, y: seed -> value; y may be a constant (the start). Returns means, noise, pass flags and the verdict."""
    def stats(seeds):
        xs = [x[s] for s in seeds if s in x]
        ys = [y] * len(xs) if isinstance(y, float) else [y[s] for s in seeds if s in y]
        if len(xs) < 2 or len(ys) < 2:
            return None
        var = [np.var(v, ddof=1) for v in ((xs,) if isinstance(y, float) else (xs, ys))]
        dof = [len(xs) - 1] + ([] if isinstance(y, float) else [len(ys) - 1])
        noise = float(np.sqrt(sum(v * d for v, d in zip(var, dof)) / sum(dof)))
        diff = float(np.mean(xs) - np.mean(ys))
        return diff, noise, abs(diff) > 2 * noise and abs(diff) > 2 * se
    ys_seeds = set(x) if isinstance(y, float) else set(y)
    first, every = stats([0, 1, 2]), stats(sorted(set(x) | ys_seeds))
    out = {"diff": every[0] if every else None, "noise": every[1] if every else None, "se": se,
           "all_seeds": ("pass" if every[2] else "no") if every else "n/a"}
    if first is None:
        out["verdict"] = "too few seeds"
        return out
    if not first[2]:
        out["verdict"] = "no difference (seeds 0-2)"
        return out
    late = [3, 4]
    if all(s in x for s in late) and (isinstance(y, float) or all(s in y for s in late)):
        yl = y if isinstance(y, float) else np.mean([y[s] for s in late])
        same = np.sign(np.mean([x[s] for s in late]) - yl) == np.sign(first[0])
        out["verdict"] = "result" if same else "not confirmed by seeds 3-4"
    else:
        out["verdict"] = "candidate"
    return out


def judge_late(x: dict, y: dict | float, se: float) -> dict:
    """judge(), with the confirming seeds = the seeds above 2 present in both arms
    (y may be a constant: the start)."""
    j = judge(x, y, se)
    yv = (lambda s: y) if isinstance(y, float) else (lambda s: y[s])
    late = sorted(s for s in set(x) if s > 2 and (isinstance(y, float) or s in y))
    if j["verdict"] == "candidate" and late:
        first = np.mean([x[s] - yv(s) for s in (0, 1, 2)])
        lt = np.mean([x[s] - yv(s) for s in late])
        j["verdict"] = ("result" if np.sign(lt) == np.sign(first) else "not confirmed") + f" (seeds {late})"
    return j


# One plot style for every figure. Okabe-Ito colors (safe for color-blind readers): depth 2 in blues, depth 4 in
# oranges, A gray, C green. Bands differ by shade and by marker.
ARMS = ("d2H_low", "d2H_mid", "d2H_high", "d4H_low", "d4H_mid", "d4H_high", "A", "C")
ARM_LABEL = {"d2H_low": "depth 2, low p", "d2H_mid": "depth 2, mid p", "d2H_high": "depth 2, high p",
             "d4H_low": "depth 4, low p", "d4H_mid": "depth 4, mid p", "d4H_high": "depth 4, high p",
             "A": "A: random sampler", "C": "C: p(1-p) sampler"}
DEPTH_COLOR = {2: "#0072B2", 4: "#D55E00"}
ARM_COLOR = {"d2H_low": "#56B4E9", "d2H_mid": "#0072B2", "d2H_high": "#003F63",
             "d4H_low": "#F0A35E", "d4H_mid": "#D55E00", "d4H_high": "#8A3C00",
             "A": "#7F7F7F", "C": "#009E73"}
BAND_MARKER = {"low": "v", "mid": "o", "high": "^"}


def plot_style() -> None:
    """Apply the shared matplotlib style (call before making a figure)."""
    import matplotlib as mpl
    mpl.rcParams.update({"figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.3, "legend.frameon": False, "pdf.fonttype": 42})
