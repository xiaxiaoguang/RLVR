"""Z4, error analysis: why does depth-2 training lose skill on deep problems while depth-4 training keeps it?

    .venv/bin/python experiments/depth-passrate-grid/analysis/z4_errors.py [--out figures/depth-passrate-grid]

Reads, for the 30 grid runs (rlvr.analysis.run_folders("grid")), each run's eval_problems.jsonl: one row per
(eval step, eval set, problem) with the greedy answer's `correct`, `err_type` and `err_step`. It keeps steps 0 and
100 and the tests E2:d4 (450 problems), E2:d5 (450), D5 (1500, all depth 5) and E2d5+D5 (the two depth-5 tests
pooled, 1950; test membership from rlvr.analysis.load_tests). Problem metadata (n_ops) comes from
data/tree-v1/eval/v1/E2.jsonl and D5.jsonl. Step 0 is the same base model in every run; the script stops if the
step-0 rows differ between runs, and then treats step 0 as one fixed "base" value (no seed spread).

What err_type and err_step mean (rlvr/steps.py:32-55, called by rlvr/evaluate.py:66). The answer must write one
line `Fxx(args)=value;` per operator node of the expression tree, in post-order (children left to right before
their parent, the order the pretraining targets use: rlvr/tree_task.py:159-168). The checker walks the expected
lines in that order and reports the first problem:
  wrong_func    line j names a different operator than the node due at step j (the model picked the wrong next
                node of the tree, or misread its name)
  copy          right operator, but its arguments differ (a leaf copied wrong, or a child's result carried wrong)
  apply         right operator and arguments, wrong result (the function itself applied wrong)
  missing_step  the answer stops after j correct lines
  extra_step    all lines right, then more lines
  format        no <eos> or no parsable `A:` answer
  answer_copy   all lines right, but the `A:` answer differs from the last line's value
  ok            none of these
err_step is 0-based: the index j of the first wrong line in that post-order list (0 = the first line), so it also
equals the number of correct lines written before the error. It is n_ops for extra_step, format and answer_copy,
and empty for ok. Here wrong_func, copy and apply keep their names; the other four (together under 0.3% of rows)
are summed as "other".
`correct` is the reward (the final answer is right). It can be true when err_type is not ok (the right answer
after a wrong line, about 1% of rows), so "share ok" and accuracy differ a little. Accuracy uses `correct`.

Chain length. The number of steps a problem needs is its n_ops, the number of operator nodes; the checker expects
exactly one line per node (expected_steps returns p.trace, and the script checks len(trace) == n_ops for every
eval problem). Depth-4 problems have 4-8 steps, depth-5 problems 5-10.

What it computes, for each test, arm (all six grid arms), seed and step:
  1. Error-type mix: the share of problems in each type (ok, wrong_func, copy, apply, other).
  2. Where errors fall. A step k (0-based) of a problem with n steps sits at relative position (k + 0.5) / n,
     put in thirds: first, middle, last third of the chain (the +0.5 makes the thirds symmetric: for n = 4 the
     steps fall 1 / 2 / 1, for n = 5 2 / 1 / 2). Two views:
     a. step error rate (the main figure): of the steps an answer reached with every earlier line right, the
        share that are the first wrong line (wrong_func, copy, apply or missing_step). This is the proposal's
        "local step accuracy by position", and it is not shifted by errors earlier in the chain.
     b. first-error position (the supporting figure z4b): among wrong answers (correct false), the share whose
        first wrong line falls in each third, or after the last step (extra_step, format, answer_copy).
  3. Paired view (step 100 only, against the base): per seed, the count of problems fixed (base wrong, run
     right) and broken (base right, run wrong), and the error type of the broken ones at step 100.
Every value is given as the mean over seeds with sd (ddof 1), min and max over seeds (every grid arm has seeds
0-4); base rows have one value.

The rule for "real" (rlvr.analysis.judge): a difference counts only if it exceeds 2 x seed sd and 2 x se, with
se = sqrt(p (1 - p) / n), p the mean of the two values compared and n the number of problems (for the step
error rate, the mean number of steps reached by both values). judge() then asks seeds 3 and 4 to agree in sign
with seeds 0-2. Verdicts are written for D-mid against E-mid at step 100, and for each of them against the base.

Outputs in --out (default figures/depth-passrate-grid under the repo root, rlvr.config.ROOT):
  z4_errors.csv                  the numbers of the main figure, 3 panels (D-mid and E-mid on depth 4 = E2:d4 and
                                 depth 5 = E2d5+D5), exactly the numbers drawn, with the verdicts
  z4b_first_error_position.csv   the numbers of the figure of the first-error position of wrong answers
  z4_errors_by_arm.csv           every measure for every arm, test and step
plot_figures.py draws z4_errors.png/.pdf and z4b_first_error_position.png/.pdf from the first two.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rlvr.analysis import ARMS, EVAL, arm_of, judge, load_tests, run_folders, summary
from rlvr.config import ROOT
from rlvr.io import read_jsonl

TESTS = ("E2:d4", "E2:d5", "D5", "E2d5+D5")
FIG_TESTS = {"E2:d4": "depth 4", "E2d5+D5": "depth 5"}  # main figure: test -> its label
FIRST_ERROR_TESTS = {"E2:d4": "E2 depth 4", "E2:d5": "E2 depth 5", "D5": "D5 (depth 5)"}  # z4b: test -> its label
TYPES = ("ok", "wrong_func", "copy", "apply", "other")
STEP_ERR = ("wrong_func", "copy", "apply", "missing_step")
THIRDS = ("first", "middle", "last")
FIRST_BINS = THIRDS + ("after last",)
D, E = "d2H_mid", "d4H_mid"


def load() -> pd.DataFrame:
    meta = {}
    for name in ("E2", "D5"):
        for r in read_jsonl(EVAL / f"{name}.jsonl"):
            assert len(r["trace"]) == r["n_ops"], r["pid"]
            meta[(name, r["pid"])] = r["n_ops"]
    member = {(es, pid): t for t in TESTS[:3] for es, pid in load_tests()[t]}
    frames = []
    for f in run_folders("grid"):
        s = summary(f)
        x = pd.read_json(f / "eval_problems.jsonl", lines=True, dtype={"err_step": "float"})
        x = x[x.step.isin([0, 100])]
        x["test"] = [member.get(k) for k in zip(x.eval_set, x.pid)]
        x = x[x.test.notna()].copy()
        x["n_ops"] = [meta[k] for k in zip(x.eval_set, x.pid)]
        x["arm"], x["seed"] = arm_of(s["dataset"]), s["seed"]
        frames.append(x)
    df = pd.concat(frames, ignore_index=True)
    s0 = df[df.step == 0].pivot_table(index=["eval_set", "pid"], columns=["arm", "seed"], values="err_type", aggfunc="first")
    assert (s0.nunique(axis=1) == 1).all() and s0.notna().all().all(), "step-0 rows differ between runs"
    pooled = df[df.test.isin(["E2:d5", "D5"])].assign(test="E2d5+D5")
    df = pd.concat([df, pooled], ignore_index=True)
    df["etype"] = df.err_type.where(df.err_type.isin(TYPES), "other")
    return df


def measures(x: pd.DataFrame) -> list[tuple[str, str, float, float]]:
    """(measure, key, value, n) for one run (or the base) on one test."""
    n = len(x)
    out = [("share", t, float((x.etype == t).mean()), n) for t in TYPES]
    out.append(("accuracy", "correct", float(x.correct.mean()), n))
    es = x.err_step.fillna(np.inf).to_numpy()
    bad = x.err_type.isin(STEP_ERR).to_numpy()
    nops = x.n_ops.to_numpy()
    reach, fail = {t: 0 for t in THIRDS}, {t: 0 for t in THIRDS}
    for k in range(int(nops.max())):
        third = np.minimum((3 * (k + 0.5) / nops).astype(int), 2)
        live = (nops > k) & (es >= k)
        hit = live & (es == k) & bad
        for i, t in enumerate(THIRDS):
            reach[t] += int((live & (third == i)).sum())
            fail[t] += int((hit & (third == i)).sum())
    out += [("step_err_rate", t, fail[t] / reach[t], reach[t]) for t in THIRDS]
    w = x[~x.correct]
    pos = np.where(w.err_step >= w.n_ops, 3, np.minimum((3 * (w.err_step + 0.5) / w.n_ops).astype(int), 2))
    out += [("first_error", b, float((pos == i).mean()), len(w)) for i, b in enumerate(FIRST_BINS)]
    return out


def table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    base = df[(df.step == 0) & (df.arm == df.arm.iloc[0]) & (df.seed == df.seed.iloc[0])]
    for t in TESTS:
        for m, k, v, n in measures(base[base.test == t]):
            rows.append({"test": t, "arm": "base", "step": 0, "seed": -1, "measure": m, "key": k, "value": v, "n": n})
    later = df[df.step == 100]
    for (t, arm, seed), x in later.groupby(["test", "arm", "seed"]):
        for m, k, v, n in measures(x):
            rows.append({"test": t, "arm": arm, "step": 100, "seed": seed, "measure": m, "key": k, "value": v, "n": n})
        b = base[base.test == t].set_index(["eval_set", "pid"])
        r = x.set_index(["eval_set", "pid"])
        b0 = b.correct.loc[r.index].to_numpy()
        broken = r[b0 & ~r.correct.to_numpy()]
        rows.append({"test": t, "arm": arm, "step": 100, "seed": seed, "measure": "paired", "key": "fixed",
                     "value": float((~b0 & r.correct.to_numpy()).sum()), "n": len(r)})
        rows.append({"test": t, "arm": arm, "step": 100, "seed": seed, "measure": "paired", "key": "broken",
                     "value": float(len(broken)), "n": len(r)})
        for ty in TYPES[1:]:
            rows.append({"test": t, "arm": arm, "step": 100, "seed": seed, "measure": "paired",
                         "key": f"broken_{ty}", "value": float((broken.etype == ty).sum()), "n": len(r)})
    return pd.DataFrame(rows)


def summarise(per_seed: pd.DataFrame) -> pd.DataFrame:
    g = per_seed.groupby(["test", "arm", "step", "measure", "key"], sort=False)
    s = g.value.agg(mean="mean", sd=lambda v: v.std(ddof=1) if len(v) > 1 else 0.0, min="min", max="max",
                    n_seeds="size")
    s["n"] = g.n.mean()
    return s.reset_index()


def verdicts(per_seed: pd.DataFrame, s: pd.DataFrame) -> pd.DataFrame:
    """judge() for D-mid vs E-mid at step 100 and for each against the base, on every drawn number."""
    out = []
    ps = per_seed[per_seed.arm.isin([D, E])]
    base = per_seed[per_seed.arm == "base"].set_index(["test", "measure", "key"])
    for (t, m, k), x in ps.groupby(["test", "measure", "key"]):
        v = {a: dict(zip(g.seed, g.value)) for a, g in x.groupby("arm")}
        nn = {a: g.n.mean() for a, g in x.groupby("arm")}
        is_count = m == "paired"
        comps = [(D, E)] + ([] if is_count else [(D, "base"), (E, "base")])
        for a, b in comps:
            if b == "base":
                yb = float(base.loc[(t, m, k), "value"])
                p, n = (np.mean(list(v[a].values())) + yb) / 2, (nn[a] + base.loc[(t, m, k), "n"]) / 2
            else:
                yb = v[b]
                p, n = np.mean(list(v[a].values()) + list(v[b].values())) / 2, (nn[a] + nn[b]) / 2
            if is_count:  # counts out of n problems: the se of a count is n times the se of its share
                q = p / n
                se = n * np.sqrt(q * (1 - q) / n)
            else:
                se = np.sqrt(p * (1 - p) / n)
            j = judge(v[a], yb, float(se))
            out.append({"test": t, "measure": m, "key": k, "x": a, "y": b, "diff": j["diff"], "noise": j["noise"],
                        "se": se, "all_seeds": j["all_seeds"], "verdict": j["verdict"]})
    return pd.DataFrame(out)


def is_real(v: pd.DataFrame, t: str, m: str, k: str, x: str, y: str) -> bool:
    """The project's rule on all seeds and judge()'s verdict both say the difference is real."""
    r = v[(v.test == t) & (v.measure == m) & (v.key == k) & (v.x == x) & (v.y == y)].iloc[0]
    return r.all_seeds == "pass" and r.verdict.startswith("result")


def drawn_main(s: pd.DataFrame, v: pd.DataFrame) -> pd.DataFrame:
    """The numbers of the main figure: (a) error-type mix, (b) step error rate by third, (c) fixed and broken."""
    drawn = []
    for t in FIG_TESTS:  # (a) base, D-mid and E-mid
        for arm in ("base", D, E):
            q = s[(s.test == t) & (s.arm == arm) & (s.measure == "share")].set_index("key")
            drawn.append(q.reset_index().assign(panel="a"))
    for t in FIG_TESTS:  # (b) D-mid and E-mid against the base
        for third in THIRDS:
            b = float(s[(s.test == t) & (s.arm == "base") & (s.measure == "step_err_rate") & (s.key == third)]["mean"].iloc[0])
            for arm in (D, E):
                q = s[(s.test == t) & (s.arm == arm) & (s.measure == "step_err_rate") & (s.key == third)].iloc[0]
                real = is_real(v, t, "step_err_rate", third, arm, "base")
                drawn.append(pd.DataFrame([q]).assign(panel="b", base=b, change=q["mean"] - b, real_vs_base=real))
    for t in FIG_TESTS:  # (c) D-mid and E-mid
        for arm in (D, E):
            q = s[(s.test == t) & (s.arm == arm) & (s.measure == "paired")].set_index("key")
            drawn.append(q.loc[["fixed", "broken"]].reset_index().assign(panel="c"))
    return pd.concat(drawn, ignore_index=True)


def drawn_first_error(s: pd.DataFrame) -> pd.DataFrame:
    """The numbers of z4b: the first-error position of wrong answers, base, D-mid and E-mid."""
    drawn = []
    for t in FIRST_ERROR_TESTS:
        for arm in ("base", D, E):
            q = s[(s.test == t) & (s.arm == arm) & (s.measure == "first_error")].set_index("key").loc[list(FIRST_BINS)]
            drawn.append(q.reset_index().assign(test=t))
    return pd.concat(drawn, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "figures/depth-passrate-grid"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    df = load()
    per_seed = table(df)
    s = summarise(per_seed)
    order = {a: i for i, a in enumerate(("base",) + ARMS)}
    s = s.sort_values(["test", "measure", "key", "arm"], key=lambda c: c.map(order) if c.name == "arm" else c)
    v = verdicts(per_seed, s)
    s.round(5).to_csv(out / "z4_errors_by_arm.csv", index=False)

    drawn = drawn_main(s, v)
    cols = ["panel", "test", "arm", "step", "measure", "key", "mean", "sd", "min", "max", "n_seeds", "n", "base", "change",
            "real_vs_base"]
    drawn = drawn.reindex(columns=cols)
    keyed = v.assign(comp=v.x.map({D: "D-mid", E: "E-mid"}) + " vs " + v.y.map({E: "E-mid", "base": "base"}))
    wide = keyed.pivot_table(index=["test", "measure", "key"], columns="comp", values="verdict", aggfunc="first")
    wide.columns = [f"verdict {c}" for c in wide.columns]
    diff = keyed.pivot_table(index=["test", "measure", "key"], columns="comp", values="diff", aggfunc="first")
    diff.columns = [f"diff {c}" for c in diff.columns]
    drawn = drawn.merge(diff.join(wide).reset_index(), on=["test", "measure", "key"], how="left")
    drawn.round(5).to_csv(out / "z4_errors.csv", index=False)
    drawn_first_error(s).reindex(columns=["test", "arm", "step", "measure", "key", "mean", "sd", "min", "max", "n_seeds", "n"]) \
        .round(5).to_csv(out / "z4b_first_error_position.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    show = s[s.arm.isin(["base", D, E]) & (s.test != "E2d5+D5")]
    print(show.pivot_table(index=["test", "measure", "key"], columns="arm", values="mean").round(4).to_string())
    print(v[v.verdict.str.startswith("result") | (v.all_seeds == "pass")].round(4).to_string())


if __name__ == "__main__":
    main()
