"""G6 of README.md beside analysis/: E-mid trained with the partial reward against E-mid with the binary reward.

    .venv/bin/python experiments/depth-followup/analysis/g6_analysis.py --out <new folder> [--fig-dir <folder>]

Runs (runs/tree-v1/, rl-pt-tree-mix-cf0.0035-s0-<stem>-G8-s<seed>[-partial]), seeds 0-4 each:
  partial  grid_d4H_mid_s<s>-G8-s<s>-partial   E-mid, rl.reward=partial (the arm tested)
  binary   grid_d4H_mid_s<s>-G8-s<s>           E-mid, binary reward, the same set and seed (the pair of each seed)
  d2_mid   grid_d2H_mid_s<s>-G8-s<s>           D-mid, binary reward (reference for the gain per signal only)

Measures, each a change from step 0 to step 100, with the grid's definitions and code:
  P_d4   greedy accuracy on E2 depth 4 + D4 pooled (3,450); D4 at step 0 from runs/tree-v1/eval_d34/base, at step
         100 from eval_d34/<run> (d34_analysis.dk_correct)                          [primary]
  M1     own cell test, cell:d4H_mid (200; grid_analysis.Run)                        [primary]
  M3     E2 depth 5 + D5 pooled (1,950; grid_analysis.Run)                           [secondary]
  M1r    mean of the three depth-4 cell tests (grid_analysis.Run)                    [secondary]
  S5     depth-5 step score: mean leading correct step lines (n_correct of eval_problems.jsonl) on E2d5+D5, as
         z5_step_score.py                                                             [secondary]
  Z4 thirds  step error rate at step 100 (not a change) in the first, middle and last thirds of the chain on E2d5+D5:
         of the steps reached with all earlier lines right, the share that are the first wrong line
         (z4_errors.measures); middle and last are the pre-registered ones, first is reported too [secondary]
  M5, M5r  M1 or M1r divided by the signal groups of steps 1-100. Every arm uses Sig_bin: groups with both right
         and wrong final answers, counted again from rollouts.jsonl with the binary reward
         (followup_signals.signals). For the binary runs the script asserts that Sig_bin equals the logged count
         and the grid's count from metrics.jsonl. Sig_part (the logged count; for partial runs: groups whose partial
         rewards differ) is reported, never used for a measure.
  The partial runs' training rewards (mean_reward, reward_d4, summary.json) are partial rewards and are not used.

The rule (rlvr.analysis.judge): judge(partial, binary, se), paired by seed only in the count; seeds 0-2 give a
candidate, seeds 3 and 4 confirm ("result"). se of each measure, as its grid script computes it, with p (or sd) taken
over both arms:
  P_d4        sqrt(p (1 - p) / 3,450), p = mean accuracy at step 100 of both arms (d34_analysis)
  M1, M3      sqrt(p (1 - p) / n) (grid_analysis.se_of; both arms use the same test, so p is pooled, not the
              root mean square of the M1 rule for different tests)
  M1r         sqrt(sum p_i (1 - p_i) / n_i) / 3 (grid_analysis.se_of)
  M5, M5r     the se of M1 or M1r divided by the mean Sig_bin of both arms (grid_analysis.se_of)
  S5          sd / sqrt(1,950), sd = root mean square over the 10 runs of both arms of the per-problem sd of the
              step score at step 100. z5_step_score.py defines it for one arm against 0 only; pooling it over the two
              arms is a choice of this script, made before seeing the G6 data.
  Z4 thirds   sqrt(p (1 - p) / n), p = mean of the two arms' mean rates, n = mean number of steps reached
              (z4_errors.verdicts)
Also, per measure, the number of seed pairs (out of 5) in which partial is above binary. For the Z4 error rates,
"above" is a higher error rate (worse).
Not judged (no comparison defined by README.md): D-mid against either E-mid arm, and each arm against its start.
D-mid's M5 and M5r are shown for reference, with the ratios of the means.

Checks done by the script: step 0 of every partial run equals step 0 of its binary pair problem for problem
(greedy answers of the same base model); Sig_bin = logged = grid count for every binary run; test sizes.

Outputs in --out: report.md, values.csv (one row per run and measure), comparisons.csv (one row per measure).
In --fig-dir (default figures/depth-followup): g6_gain_per_signal.csv/.png/.pdf (M5 and M5r per 10,000 Sig_bin
groups, three arms, a dot per seed) and g6_partial_vs_binary.csv/.png/.pdf (partial minus binary by seed on the
primary and secondary accuracy measures, with the 2 se and 2 noise bars of the rule).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parents[1] / "depth-passrate-grid/analysis"))
sys.path.insert(0, str(HERE))

from rlvr.analysis import ARM_COLOR, EVAL, MODEL, RUNS, judge, load_tests, plot_style  # noqa: E402
from rlvr.config import ROOT  # noqa: E402
from rlvr.io import read_jsonl  # noqa: E402

import d34_analysis as d34  # noqa: E402
import grid_analysis as ga  # noqa: E402
import z4_errors as z4  # noqa: E402
from followup_signals import signals  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)
ARMS = {"partial": ("grid_d4H_mid", "-partial"), "binary": ("grid_d4H_mid", ""), "d2_mid": ("grid_d2H_mid", "")}
LABEL = {"partial": "E-mid, partial reward", "binary": "E-mid, binary reward", "d2_mid": "D-mid, binary reward"}
COLOR = {"partial": "#CC79A7", "binary": ARM_COLOR["d4H_mid"], "d2_mid": ARM_COLOR["d2H_mid"]}
S5_TEST = "E2d5+D5"
ACC = ("P_d4", "M1", "M3", "M1r")  # accuracy changes
PER_SIG = ("M5", "M5r")
THIRDS = tuple(f"Z4_{t}" for t in z4.THIRDS)
ORDER = ("P_d4", "M1", "M3", "S5", "M1r", "Z4_middle", "Z4_last", "Z4_first", "M5", "M5r")
PRIMARY = ("P_d4", "M1")


def folder(arm: str, s: int) -> Path:
    stem, tag = ARMS[arm]
    return RUNS / f"rl-{MODEL}-{stem}_s{s}-G8-s{s}{tag}"


def eval_frame(f: Path, meta: dict) -> pd.DataFrame:
    """eval_problems.jsonl rows of E2 and D5 at steps 0 and 100, with n_ops and the z4 error type."""
    x = pd.read_json(f / "eval_problems.jsonl", lines=True, dtype={"err_step": "float"})
    x = x[x.step.isin([0, 100]) & x.eval_set.isin(["E2", "D5"])].copy()
    x["n_ops"] = [meta.get(k) for k in zip(x.eval_set, x.pid)]
    x["etype"] = x.err_type.where(x.err_type.isin(z4.TYPES), "other")
    return x


def run_values(arm: str, s: int, tests: dict, meta: dict, d4: dict) -> dict:
    """Measure -> (value, value at step 100, extra) for one run."""
    f = folder(arm, s)
    r = ga.Run(f, tests)
    assert r.seed == s and r.arm == ARMS[arm][0].removeprefix("grid_"), f
    sig = signals(f, steps=(100,))[100]
    assert sig["logged"] == r.signals[100], (f.name, sig, r.signals[100])  # recount = metrics.jsonl count
    if arm != "partial":  # binary reward: the count again from completions must equal the logged count
        assert sig["binary"] == sig["logged"], (f.name, sig)
    r.signals = {100: sig["binary"]}  # every M5 below divides by Sig_bin
    out = {m: (*r.value(m, 100), None) for m in ("M1", "M1r", "M3", "M5", "M5r")}
    out["Sig_bin"] = (float(sig["binary"]), None, None)
    out["Sig_part"] = (float(sig["logged"]), None, None)
    out["_acc100"] = {t: r.acc(100, t) for t in tests}
    if arm == "d2_mid":
        return out
    # P_d4 (d34_analysis): E2 depth 4 from this run, D4 from the base model (step 0) and eval_d34/<run> (step 100)
    e2 = {(x["step"], x["pid"]): bool(x["correct"]) for x in read_jsonl(f / "eval_problems.jsonl")
          if x["eval_set"] == "E2" and x["step"] in (0, 100)}
    e2_pids = [pid for _, pid in tests["E2:d4"]]
    end = d34.dk_correct(RUNS / "eval_d34" / f.name, 4)
    assert len(e2_pids) == 450 and len(d4) == 3000 and set(end) == set(d4), f
    start = [e2[(0, p)] for p in e2_pids] + [d4[p] for p in d4]
    now = [e2[(100, p)] for p in e2_pids] + [end[p] for p in d4]
    out["P_d4"] = (float(np.mean(now) - np.mean(start)), float(np.mean(now)), None)
    # S5 (z5_step_score) and the Z4 thirds (z4_errors.measures) on E2 depth 5 + D5
    x = eval_frame(f, meta)
    key = set(tests[S5_TEST])
    x = x[[k in key for k in zip(x.eval_set, x.pid)]]
    assert len(x) == 2 * 1950, f
    s0, s1 = (x[x.step == st].set_index(["eval_set", "pid"]).n_correct.astype(float) for st in (0, 100))
    out["S5"] = (float(s1.mean() - s0.mean()), float(s1.mean()), float(s1.var(ddof=1)))
    for m, k, v, n in z4.measures(x[x.step == 100]):
        if m == "step_err_rate":
            out[f"Z4_{k}"] = (v, v, n)  # a rate at step 100; extra = steps reached
    out["_step0"] = x[x.step == 0].set_index(["eval_set", "pid"])[["correct", "n_correct", "err_type"]]
    out["_z4base"] = {f"Z4_{k}": v for m, k, v, _ in z4.measures(x[x.step == 0]) if m == "step_err_rate"}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig-dir", default=str(ROOT / "figures/depth-followup"))
    a = ap.parse_args()
    out, figdir = Path(a.out), Path(a.fig_dir)
    tests = load_tests()
    meta = {(n, r["pid"]): r["n_ops"] for n in ("E2", "D5") for r in read_jsonl(EVAL / f"{n}.jsonl")}
    d4 = d34.dk_correct(RUNS / "eval_d34" / "base", 4)
    V = {arm: {s: run_values(arm, s, tests, meta, d4) for s in SEEDS} for arm in ARMS}
    for s in SEEDS:  # the same base model at step 0: greedy answers must agree problem for problem
        assert V["partial"][s]["_step0"].equals(V["binary"][s]["_step0"]), f"step 0 differs, seed {s}"
        assert V["binary"][s]["_step0"].equals(V["binary"][0]["_step0"]), f"step 0 differs, binary seed {s}"
    out.mkdir(parents=True, exist_ok=False)
    figdir.mkdir(parents=True, exist_ok=True)

    def vals(arm: str, m: str) -> dict[int, float]:
        return {s: V[arm][s][m][0] for s in SEEDS if m in V[arm][s]}

    measures = [m for m in ORDER] + ["Sig_bin", "Sig_part"]
    with (out / "values.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "seed", "measure", "value", "at_step_100", "extra", "sig_bin_1_100", "sig_part_1_100"])
        for arm in ARMS:
            for s in SEEDS:
                for m in measures:
                    if m in V[arm][s]:
                        v, now, extra = V[arm][s][m]
                        w.writerow([arm, s, m, f"{v:.6g}", "" if now is None else f"{now:.6g}",
                                    "" if extra is None else f"{extra:.6g}", int(V[arm][s]["Sig_bin"][0]),
                                    int(V[arm][s]["Sig_part"][0])])

    # se of each measure for partial against binary (header)
    p_test = {t: float(np.mean([V[arm][s]["_acc100"][t] for arm in ("partial", "binary") for s in SEEDS]))
              for t in tests}
    sig_mean = float(np.mean([V[arm][s]["Sig_bin"][0] for arm in ("partial", "binary") for s in SEEDS]))

    def se(m: str) -> float:
        both = [V[arm][s][m] for arm in ("partial", "binary") for s in SEEDS]
        if m == "P_d4":
            p = float(np.mean([b[1] for b in both]))
            return float(np.sqrt(p * (1 - p) / 3450))
        if m in ("M1", "M3", "M1r", "M5", "M5r"):
            return float(ga.se_of(m, "d4H_mid", p_test, tests, sig_mean))
        if m == "S5":
            return float(np.sqrt(np.mean([b[2] for b in both])) / np.sqrt(len(tests[S5_TEST])))
        p = float(np.mean([np.mean([V[arm][s][m][0] for s in SEEDS]) for arm in ("partial", "binary")]))
        n = float(np.mean([b[2] for b in both]))
        return float(np.sqrt(p * (1 - p) / n))

    comp_rows, J = [], {}
    for m in ORDER:
        x, y = vals("partial", m), vals("binary", m)
        j = judge(x, y, se(m))
        J[m] = j
        above = sum(x[s] > y[s] for s in SEEDS)
        comp_rows.append({"measure": m, "role": "primary" if m in PRIMARY else "secondary",
                          "mean_partial": np.mean(list(x.values())), "sd_partial": np.std(list(x.values()), ddof=1),
                          "mean_binary": np.mean(list(y.values())), "sd_binary": np.std(list(y.values()), ddof=1),
                          "diff": j["diff"], "diff_s012": np.mean([x[s] - y[s] for s in (0, 1, 2)]),
                          "diff_s34": np.mean([x[s] - y[s] for s in (3, 4)]), "noise": j["noise"], "se": j["se"],
                          "all_seeds": j["all_seeds"], "verdict": j["verdict"], "pairs_partial_above": above,
                          "pairs": len(SEEDS), "n_seeds": f"{len(x)},{len(y)}"})
    pd.DataFrame(comp_rows).to_csv(out / "comparisons.csv", index=False, float_format="%.6g")

    # Figure 1: gain per 10,000 binary-equivalent signal groups (M5, M5r), three arms
    fig1 = pd.DataFrame([{"measure": m, "arm": arm, "seed": s, "per_10k_sig_bin": V[arm][s][m][0] * 1e4,
                          "gain": V[arm][s][{"M5": "M1", "M5r": "M1r"}[m]][0], "sig_bin": V[arm][s]["Sig_bin"][0]}
                         for m in PER_SIG for arm in ("d2_mid", "binary", "partial") for s in SEEDS])
    fig1.to_csv(figdir / "g6_gain_per_signal.csv", index=False, float_format="%.6g")
    # Figure 2: partial minus binary by seed, accuracy measures, with the bars of the rule
    fig2 = pd.DataFrame([{"measure": m, "seed": s, "partial_minus_binary": vals("partial", m)[s] - vals("binary", m)[s],
                          "mean_diff": J[m]["diff"], "two_se": 2 * J[m]["se"], "two_noise": 2 * J[m]["noise"],
                          "verdict": J[m]["verdict"]} for m in ACC for s in SEEDS])
    fig2.to_csv(figdir / "g6_partial_vs_binary.csv", index=False, float_format="%.6g")
    draw(fig1, fig2, figdir)

    # report
    def mean_sd(arm, m, k=1.0):
        v = np.array(list(vals(arm, m).values())) * k
        if m.startswith("Sig"):
            return f"{v.mean():.0f} ({v.std(ddof=1):.0f}, {len(v)})"
        sign = "" if m.startswith("Z4") else "+"
        return f"{v.mean():{sign}.3f} ({v.std(ddof=1):.3f}, {len(v)})"

    L = ["# G6: E-mid with the partial reward against E-mid with the binary reward", "",
         "Script: `experiments/depth-followup/analysis/g6_analysis.py` (its header: measures, se, rule, choices). "
         "Pre-registration: `experiments/depth-followup/README.md` § G6.", "",
         "## Signal groups, steps 1-100: mean (sd, seeds)", "",
         "| Arm | Sig_bin (both right and wrong final answers) | Sig_part (logged: rewards not all equal) |",
         "|---|---|---|"]
    for arm in ARMS:
        L.append(f"| {LABEL[arm]} | {mean_sd(arm, 'Sig_bin')} | {mean_sd(arm, 'Sig_part')} |")
    L += ["", "Sig_part of the partial runs counts groups with any spread of partial rewards; it is not comparable "
          "with the binary runs. M5 and M5r of every arm use Sig_bin.", "",
          "## Measures, step 0 to step 100: mean (sd, seeds)", "",
          "| Measure | E-mid partial | E-mid binary | D-mid binary |", "|---|---|---|---|"]
    for m in ORDER:
        k = 1e4 if m in PER_SIG else 1
        L.append(f"| {m}{' (x 10^4)' if k > 1 else ''} | {mean_sd('partial', m, k)} | {mean_sd('binary', m, k)} "
                 f"| {mean_sd('d2_mid', m, k) if m in V['d2_mid'][0] else ''} |")
    L += ["", "Z4 rows are the step error rate at step 100, not a change. At step 0 (the base model) they are "
          + ", ".join(f"{m.removeprefix('Z4_')} {V['binary'][0]['_z4base'][m]:.3f}" for m in THIRDS) + ".", "",
          "## Partial against binary (judge; seeds 0-2 candidate, seeds 3-4 confirm)", "",
          "| Measure | Role | Partial - binary, 5 seeds | Seeds 0-2 | Seeds 3-4 | Noise | 2 se | All seeds | Verdict "
          "| Pairs partial > binary |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in comp_rows:
        k = 1e4 if r["measure"] in PER_SIG else 1
        L.append(f"| {r['measure']}{' (x 10^4)' if k > 1 else ''} | {r['role']} | {r['diff'] * k:+.4f} "
                 f"| {r['diff_s012'] * k:+.4f} | {r['diff_s34'] * k:+.4f} | {r['noise'] * k:.4f} "
                 f"| {2 * r['se'] * k:.4f} | {r['all_seeds']} | {r['verdict']} | {r['pairs_partial_above']} of 5 |")
    L += ["", "For the Z4 rows, partial > binary means a higher error rate (worse).", "",
          "## Gain per binary-equivalent signal group, against D-mid (reference, not judged)", "",
          "| Measure | D-mid / E-mid binary | D-mid / E-mid partial |", "|---|---|---|"]
    for m in PER_SIG:
        d = np.mean(list(vals("d2_mid", m).values()))
        L.append(f"| {m} | {d / np.mean(list(vals('binary', m).values())):.2f} "
                 f"| {d / np.mean(list(vals('partial', m).values())):.2f} |")
    (out / "report.md").write_text("\n".join(L) + "\n")
    print(f"wrote {out}/report.md, values.csv, comparisons.csv; figures in {figdir}")


def draw(fig1: pd.DataFrame, fig2: pd.DataFrame, figdir: Path) -> None:
    plot_style()
    arms = ("d2_mid", "binary", "partial")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"wspace": 0.35})
    for ax, m, title in zip(axes, PER_SIG, ("own cell test (M5)", "three cell tests of its depth (M5r)")):
        d = fig1[fig1.measure == m]
        for i, arm in enumerate(arms):
            v = d[d.arm == arm].per_10k_sig_bin.to_numpy()
            ax.scatter(v, [len(arms) - 1 - i] * len(v), s=60, color=COLOR[arm], edgecolor="white", lw=1.2, zorder=3)
            ax.plot([v.mean()] * 2, [len(arms) - 1 - i - 0.28, len(arms) - 1 - i + 0.28], color="black", lw=2.5,
                    zorder=4)
            ax.text(1.02, len(arms) - 1 - i, f"{v.mean():.2f}", transform=ax.get_yaxis_transform(), va="center")
        ax.axvline(0, color="#555555", lw=1)
        ax.set_yticks(range(len(arms))[::-1], [LABEL[a] for a in arms] if ax is axes[0] else [""] * len(arms))
        ax.set_ylim(-0.6, len(arms) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("accuracy gain per 10,000 signal groups")
    fig.suptitle("Gain per signal group, steps 0 to 100: the partial reward does not close the depth-4 gap",
                 x=0.02, ha="left", fontsize=13)
    fig.text(0.02, -0.04, "Dots: seeds 0-4; black tick: mean. A signal group has both right and wrong final answers "
             "among its 8 answers, counted the same way for every arm,\nalso for the partial-reward runs. Gain: change "
             "of greedy accuracy on the arm's own cell test (left) or the mean of its depth's three cell tests "
             "(right).\nD-mid trains on depth-2 problems, both E-mid arms on the same depth-4 sets.",
             fontsize=9, color="#444444", va="top")
    save(fig, figdir, "g6_gain_per_signal")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    names = {"P_d4": "P_d4: depth 4 (E2 + D4)", "M1": "M1: own cell test", "M3": "M3: depth 5 (E2 + D5)",
             "M1r": "M1r: depth-4 cell tests"}
    for i, m in enumerate(ACC):
        d = fig2[fig2.measure == m]
        y = len(ACC) - 1 - i
        bar = max(d.two_se.iloc[0], d.two_noise.iloc[0])
        ax.fill_betweenx([y - 0.32, y + 0.32], -bar, bar, color="#DDDDDD", zorder=1)
        ax.scatter(d.partial_minus_binary, [y] * len(d), s=60, color=COLOR["partial"], edgecolor="white", lw=1.2,
                   zorder=3)
        ax.plot([d.mean_diff.iloc[0]] * 2, [y - 0.3, y + 0.3], color="black", lw=2.5, zorder=4)
        ax.text(1.02, y, f"{d.mean_diff.iloc[0]:+.3f}", transform=ax.get_yaxis_transform(), va="center")
    ax.axvline(0, color="#555555", lw=1)
    ax.set_yticks(range(len(ACC))[::-1], [names[m] for m in ACC])
    ax.set_ylim(-0.6, len(ACC) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("partial minus binary, change of greedy accuracy (same seed and set)")
    ax.set_title("E-mid: partial reward against binary reward, by seed", loc="left", fontsize=13)
    verdicts = sorted(set(fig2.verdict))
    fig.text(0.02, -0.06, "Dots: seed pairs 0-4 (same set and seed, only the reward differs); black tick: mean "
             "difference.\nGray band: plus or minus the larger of 2 se and 2 noise (5 seeds). Verdicts of the rule: "
             + "; ".join(verdicts) + ".", fontsize=9, color="#444444", va="top")
    save(fig, figdir, "g6_partial_vs_binary")


def save(fig, figdir: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"{name}.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    main()
