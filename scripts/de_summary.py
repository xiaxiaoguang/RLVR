"""Compare the D-vs-E arms after their GRPO runs: per run, per arm, and the decision rule per pair of arms.

    python scripts/de_summary.py runs/tree-v1/rl-...-de_d2L_500-G8-s0 [...more run dirs] \\
        --baseline-arms de_d2L_500 de_d2H_500 --treatment-arm de_d4H_500 [--out-dir <dir>]
    python scripts/de_summary.py --jobs runs/tree-v1/rl_sweep/d-vs-e/jobs.json \\
        --baseline-arms de_d2L_500 de_d2H_500 --treatment-arm de_d4H_500 --out-dir runs/tree-v1/rl_sweep/d-vs-e/de

Reads each run's summary.json, eval.jsonl, metrics.jsonl and run_config.yaml (formats: scripts/grpo.py header).
A run without summary.json is listed as unfinished and left out. The arm of a run is summary["dataset"]; every
finished run must belong to one of the arms given and all must share the base model and the number of steps.

Per run, the outcome measures are changes from the step-0 eval to the final-step eval: greedy accuracy of E1,
E2, E3, E4 and probe (overall rows); E2 accuracy at depth 5 alone and at depths 2-4 pooled (weighted by n, as
grpo.summarise_eval pools groups); step_score and step_frac of E2, E3, E4 and probe. Training measures: mean
training reward and mean signal_frac over the 10 steps ending at steps 1 (the first 10 steps), 100, 250 and
500 (empty if the run is shorter); signal_low_from, the first step t (t >= 25) from which the mean signal_frac
of the 25 steps ending at t stays below 0.10 to the end (empty if never); mean completion length over the run;
minutes, eval minutes, git commit, GPU name (run_config.yaml env.gpu) and seed.

Per arm and measure: number of runs n, mean, sample std (ddof 1), min, max (never a best run).
Decision rule (docs/design.md "Decision rules"), for each (baseline arm, treatment arm) pair and outcome measure:
noise = pooled std over all arms given (sqrt of the mean per-arm sample variance weighted by n - 1);
difference = treatment mean - baseline mean; verdict "no difference" if |difference| < 2 x noise, else
"E higher" or "E lower". A 95% Welch t-interval of the difference is added as extra information. If an arm
has fewer than 2 finished runs, only the per-run tables are given and no verdict.

Output: printed Markdown (per-run table, training-signal table, per-arm table, verdict table per pair); with
--out-dir also de_summary.md, de_runs.csv, de_arms.csv, de_verdicts.csv and de_curves.png (per arm the mean
over seeds with a min-max band, against step: E2 accuracy, E3 step score, E2 depth-5 accuracy, probe accuracy,
training reward, signal_frac).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import stats  # noqa: E402

from grpo import summarise_eval  # noqa: E402

from rlvr.io import read_jsonl  # noqa: E402

ACC_SETS = ("E1", "E2", "E3", "E4", "probe")
STEP_SETS = ("E2", "E3", "E4", "probe")
OUTCOMES = ([f"{s}_acc" for s in ACC_SETS] + ["E2_d5_acc", "E2_d2-4_acc"]
            + [f"{s}_{k}" for s in STEP_SETS for k in ("step_score", "step_frac")])
WINDOWS = (1, 100, 250, 500)
TRAINING = ([f"reward_w{s}" for s in WINDOWS] + [f"signal_w{s}" for s in WINDOWS]
            + ["signal_low_from", "mean_len", "minutes", "eval_minutes"])
LOW_SIGNAL, LOW_WINDOW = 0.10, 25


def eval_measures(rows: list[dict]) -> dict:
    """The outcome measures (not yet as changes) from the eval.jsonl rows of one step."""
    acc = summarise_eval(rows)
    pooled = summarise_eval([{**r, "depth": "2-4"} for r in rows
                             if r["eval_set"] == "E2" and r["depth"] in (2, 3, 4)])
    overall = {r["eval_set"]: r for r in rows if r["depth"] == "all" and r["group"] == "all"}
    out = {f"{s}_acc": acc.get(s, {}).get("all") for s in ACC_SETS}
    out["E2_d5_acc"] = acc.get("E2", {}).get("d5")
    out["E2_d2-4_acc"] = pooled.get("E2", {}).get("d2-4")
    for s in STEP_SETS:
        for k in ("step_score", "step_frac"):
            out[f"{s}_{k}"] = overall[s][k] if s in overall else None
    return out


def window_mean(m: pd.DataFrame, col: str, end: int) -> float:
    """Mean of `col` over the 10 steps ending at `end` (end 1: the first 10 steps); NaN if any is missing."""
    lo, hi = (1, 10) if end == 1 else (end - 9, end)
    sel = m[(m.step >= lo) & (m.step <= hi)]
    return float(sel[col].mean()) if len(sel) == hi - lo + 1 else float("nan")


def signal_low_from(m: pd.DataFrame) -> int | None:
    """First step t from which the mean signal_frac of the 25 steps ending at t stays below 0.10."""
    rm = m.set_index("step").signal_frac.rolling(LOW_WINDOW).mean().dropna()
    first = None
    for step, v in zip(rm.index[::-1], rm.to_numpy()[::-1]):
        if v >= LOW_SIGNAL:
            break
        first = int(step)
    return first


def run_measures(run_dir: Path) -> dict | None:
    """One row per finished run (None if summary.json is missing)."""
    if not (run_dir / "summary.json").exists():
        return None
    s = json.loads((run_dir / "summary.json").read_text())
    env = yaml.safe_load((run_dir / "run_config.yaml").read_text()).get("env") or {}
    ev = read_jsonl(run_dir / "eval.jsonl")
    steps = sorted({r["step"] for r in ev})
    if not steps or steps[0] != 0 or steps[-1] != s["steps"]:
        raise SystemExit(f"{run_dir}: evals at steps {steps[:1]}..{steps[-1:]}, expected 0..{s['steps']}")
    first = eval_measures([r for r in ev if r["step"] == 0])
    final = eval_measures([r for r in ev if r["step"] == s["steps"]])
    missing = [k for k in OUTCOMES if first[k] is None or final[k] is None]
    if missing:
        raise SystemExit(f"{run_dir}: no step-0 or final value for {missing}")
    m = pd.DataFrame(read_jsonl(run_dir / "metrics.jsonl"))
    row = {"run": s["run_name"], "arm": s["dataset"], "seed": s["seed"], "model_id": s["model_id"],
           "steps": s["steps"], **{k: final[k] - first[k] for k in OUTCOMES}}
    row.update({f"reward_w{w}": window_mean(m, "mean_reward", w) for w in WINDOWS})
    row.update({f"signal_w{w}": window_mean(m, "signal_frac", w) for w in WINDOWS})
    row.update({"signal_low_from": signal_low_from(m), "mean_len": float(m.mean_len.mean()),
                "minutes": s["minutes"], "eval_minutes": s["eval_minutes"], "git_commit": s["git_commit"],
                "gpu": env.get("gpu")})
    return row


def arm_stats(runs: pd.DataFrame, arms: list[str], measures: list[str]) -> pd.DataFrame:
    rows = []
    for k in measures:
        for arm in arms:
            v = pd.to_numeric(runs.loc[runs.arm == arm, k], errors="coerce").dropna()
            rows.append({"measure": k, "arm": arm, "n": len(v), "mean": v.mean() if len(v) else np.nan,
                         "sd": v.std(ddof=1) if len(v) > 1 else np.nan,
                         "min": v.min() if len(v) else np.nan, "max": v.max() if len(v) else np.nan})
    return pd.DataFrame(rows)


def verdicts(st: pd.DataFrame, baselines: list[str], treatment: str) -> pd.DataFrame:
    rows = []
    for k in OUTCOMES:
        a = st[st.measure == k].set_index("arm")
        noise = math.sqrt(((a.n - 1) * a.sd ** 2).sum() / (a.n - 1).sum())
        t = a.loc[treatment]
        for b_name in baselines:
            b = a.loc[b_name]
            diff = t["mean"] - b["mean"]
            ratio = abs(diff) / noise if noise > 0 else (math.inf if diff else 0.0)
            verdict = "no difference" if diff == 0 or abs(diff) < 2 * noise else ("E higher" if diff > 0 else "E lower")
            vt, vb = t.sd ** 2 / t.n, b.sd ** 2 / b.n
            se = math.sqrt(vt + vb)
            if se > 0:
                df = (vt + vb) ** 2 / (vt ** 2 / (t.n - 1) + vb ** 2 / (b.n - 1))
                h = stats.t.ppf(0.975, df) * se
            else:
                df, h = float("nan"), 0.0
            rows.append({"baseline": b_name, "treatment": treatment, "measure": k, "n_baseline": int(b.n),
                         "n_treatment": int(t.n), "mean_baseline": b["mean"], "mean_treatment": t["mean"],
                         "diff": diff, "noise": noise, "ratio": ratio, "verdict": verdict,
                         "welch_lo": diff - h, "welch_hi": diff + h, "welch_df": df})
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame) -> str:
    def fmt(v):
        if v is None or (not isinstance(v, str) and pd.isna(v)):
            return ""
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    out = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    out += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def curves(run_dirs: dict[str, Path], runs: pd.DataFrame, arms: list[str], path: Path) -> None:
    panels = [("E2 greedy accuracy", "eval", "E2_acc"), ("E3 step score", "eval", "E3_step_score"),
              ("E2 depth-5 accuracy", "eval", "E2_d5_acc"), ("probe greedy accuracy", "eval", "probe_acc"),
              ("training reward", "metrics", "mean_reward"), ("signal_frac", "metrics", "signal_frac")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), squeeze=False)
    for ax, (title, kind, key) in zip(axes.flat, panels):
        for arm in arms:
            names = runs.loc[runs.arm == arm, "run"].tolist()
            series = {}
            for name in names:
                d = run_dirs[name]
                if kind == "metrics":
                    m = pd.DataFrame(read_jsonl(d / "metrics.jsonl"))
                    series[name] = m.set_index("step")[key]
                else:  # the same computation as the tables, at every eval step that has the measure
                    ev = read_jsonl(d / "eval.jsonl")
                    at = {st: eval_measures([r for r in ev if r["step"] == st])[key]
                          for st in sorted({r["step"] for r in ev})}
                    series[name] = pd.Series({st: v for st, v in at.items() if v is not None}, dtype=float)
            if not series:
                continue
            df = pd.DataFrame(series).sort_index()
            line, = ax.plot(df.index, df.mean(axis=1), lw=1.2, label=f"{arm} (n={len(series)})")
            ax.fill_between(df.index, df.min(axis=1), df.max(axis=1), color=line.get_color(), alpha=0.2)
        ax.set(title=title, xlabel="step")
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.suptitle("mean over seeds, band = min to max")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="*")
    ap.add_argument("--jobs", default=None, help="a sweep's jobs.json; its run_dir entries are added")
    ap.add_argument("--baseline-arms", nargs="+", required=True)
    ap.add_argument("--treatment-arm", required=True)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)
    dirs = [Path(d) for d in args.run_dirs]
    if args.jobs:
        dirs += [Path(j["run_dir"]) for j in json.loads(Path(args.jobs).read_text())]
    if not dirs:
        raise SystemExit("no run directories: give them as arguments or with --jobs")
    arms = list(dict.fromkeys([*args.baseline_arms, args.treatment_arm]))
    rows, unfinished, run_dirs = [], [], {}
    for d in dict.fromkeys(dirs):
        r = run_measures(d)
        if r is None:
            unfinished.append(str(d))
            continue
        if r["arm"] not in arms:
            raise SystemExit(f"{d}: arm {r['arm']!r} is not one of {arms}")
        rows.append(r)
        run_dirs[r["run"]] = d
    if not rows:
        raise SystemExit(f"no finished runs (unfinished: {unfinished})")
    runs = pd.DataFrame(rows).sort_values(["arm", "seed"]).reset_index(drop=True)
    runs["signal_low_from"] = runs.signal_low_from.astype("Int64")
    for k in ("model_id", "steps"):
        if runs[k].nunique() > 1:
            raise SystemExit(f"finished runs differ in {k}: {sorted(runs[k].unique().tolist())}")
    n_by_arm = {a: int((runs.arm == a).sum()) for a in arms}

    md = [f"# D-vs-E summary: {len(runs)} finished runs ({', '.join(f'{a} {n}' for a, n in n_by_arm.items())}), "
          f"base {runs.model_id.iloc[0]}, {runs.steps.iloc[0]} steps", ""]
    if len(set(n_by_arm.values())) > 1:
        md += [f"**Unequal numbers of finished runs per arm:** {n_by_arm}", ""]
    if unfinished:
        md += [f"Unfinished (no summary.json), left out: {len(unfinished)}", ""] + [f"- {u}" for u in unfinished] + [""]
    md += ["## Per run: change from the step-0 eval to the final eval (1 run per row)", "",
           md_table(runs[["run", "arm", "seed", *OUTCOMES]]), "",
           "## Training signal per run (1 run per row)", "",
           md_table(runs[["run", "arm", "seed", *TRAINING, "gpu", "git_commit"]]), ""]
    out = {"runs": runs, "unfinished": unfinished, "n_by_arm": n_by_arm, "arms": None, "verdicts": None}
    if min(n_by_arm.values()) < 2:
        md += [f"**No verdict possible:** an arm has fewer than 2 finished runs ({n_by_arm}).", ""]
    else:
        st = arm_stats(runs, arms, OUTCOMES + TRAINING)
        md += ["## Per arm (n = runs with a value; sd = sample std, ddof 1)", "", md_table(st), ""]
        vd = verdicts(st, args.baseline_arms, args.treatment_arm)
        for b in args.baseline_arms:
            md += [f"## Verdicts: {args.treatment_arm} - {b} (rule: no difference if |diff| < 2 x noise; "
                   "noise = pooled std over all arms; Welch 95% interval as extra information)", "",
                   md_table(vd[vd.baseline == b].drop(columns=["baseline", "treatment"])), ""]
        out.update(arms=st, verdicts=vd)
    text = "\n".join(md)
    print(text)
    if args.out_dir:
        od = Path(args.out_dir)
        od.mkdir(parents=True, exist_ok=True)
        (od / "de_summary.md").write_text(text + "\n")
        runs.to_csv(od / "de_runs.csv", index=False)
        if out["arms"] is not None:
            out["arms"].to_csv(od / "de_arms.csv", index=False)
            out["verdicts"].to_csv(od / "de_verdicts.csv", index=False)
        curves(run_dirs, runs, arms, od / "de_curves.png")
        print(f"-> {od}")
    return out


if __name__ == "__main__":
    main()
