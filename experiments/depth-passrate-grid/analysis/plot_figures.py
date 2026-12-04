"""Draw every figure of figures/depth-passrate-grid/ from its CSV file. It needs no run folders.

    .venv/bin/python experiments/depth-passrate-grid/analysis/plot_figures.py [--dir figures/depth-passrate-grid]

Reads the CSV files in --dir and writes each figure beside its CSV as <name>.png and <name>.pdf. The CSV files are
in git; the PNG and PDF files are not (.gitignore), so run this script to see the figures.

The z*.py scripts in this folder read the run folders and write the CSV files. The header of each z*.py script
says what its numbers mean and how its figure draws them. This script holds only the drawing code.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from rlvr.analysis import (ARM_COLOR, ARM_LABEL, ARMS, BAND_MARKER, BANDS, DEPTH_COLOR,  # noqa: E402
                           plot_style)
from rlvr.config import ROOT  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import z1_gain_vs_signal as z1m  # noqa: E402
import z2_transfer_grid as z2m  # noqa: E402
import z3_signal_curves as z3m  # noqa: E402
import z4_errors as z4m  # noqa: E402
import z5_step_score as z5m  # noqa: E402


def save(fig, out: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {out}/{name}.png, .pdf")


Z1_TEXT = {  # name -> (y label, title)
    "z1_gain_vs_signal": ("change in mean accuracy on the 3 cell tests of its depth",
                          "One signal group buys less gain at depth 4 than at depth 2: two lines, not one"),
    "z1b_gain_vs_signal_m1": ("change in accuracy on its own cell test",
                              "On each arm's own test, the gain also depends on where the test starts")}


def z1(out: Path) -> None:
    for name in z1m.FIGS:
        ylabel, title = Z1_TEXT[name]
        df = pd.read_csv(out / f"{name}.csv")
        measure = df.measure.iloc[0]
        steps = sorted(df.step.unique())
        start = df.drop_duplicates("arm").set_index("arm").step0_own_cell
        start_note = ("Step-0 accuracy of each cell test (low / mid / high band):  "
                      + "   ".join(f"depth {d}: " + " / ".join(f"{start[f'd{d}H_{b}']:.3f}" for b in BANDS)
                                 for d in (2, 4)))
        slope = {(S, d): float(g.slope_depth.iloc[0]) for (S, d), g in df.groupby(["step", "depth"])}

        fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
        xmax = df.signals.max() * 1.05
        for ax, S in zip(axes, steps):
            ax.axhline(0, color="0.4", lw=0.8)
            for d in (2, 4):
                g = df[(df.step == S) & (df.depth == d)]
                xs = np.array([0, g.signals.max()])
                ax.plot(xs, slope[(S, d)] * xs, color=DEPTH_COLOR[d], lw=2, alpha=0.6, zorder=1)
                ax.text(xs[1], slope[(S, d)] * xs[1], f"  {slope[(S, d)] * 1000:.3f} per 1k",
                        color="0.15", fontsize=10, va="center", ha="left")
                for b in BANDS:
                    gb = g[g.band == b]
                    ax.scatter(gb.signals, gb.change, s=60, marker=BAND_MARKER[b], color=DEPTH_COLOR[d],
                               edgecolor="white", linewidth=1, zorder=3)
            ax.set_xlim(0, xmax * 1.12)
            ax.set_title(f"after {S} steps", fontsize=13)
            ax.set_xlabel(f"signal groups in steps 1–{S} (count)", fontsize=12)
        axes[0].set_ylabel(f"{measure}: {ylabel}\n(accuracy, step 0 → S)", fontsize=12)

        handles = ([Line2D([], [], color=DEPTH_COLOR[d], lw=2, alpha=0.6, label=f"depth {d}: line through 0 (guide)")
                    for d in (2, 4)]
                   + [Line2D([], [], ls="", marker=BAND_MARKER[b], color="0.35", markersize=8, label=f"{b} p band")
                      for b in BANDS])
        fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.0), fontsize=11)
        what = "its depth's 3 cell tests (M1r)" if measure == "M1r" else "its own cell test (M1)"
        fig.suptitle(f"{title}\none point per run (6 arms × 5 seeds); y = gain on {what}", fontsize=14, y=1.02)
        fig.text(0.5, -0.14, start_note + ".\nNumber by each line: its slope, the gain per 1,000 signal groups.",
                 ha="center", fontsize=10, color="0.25")
        save(fig, out, name)


def z2(out: Path) -> None:
    depths = z2m.DEPTHS
    df = pd.read_csv(out / f"{z2m.NAME}.csv")
    mean = df.pivot(index="arm", columns="test_depth", values="mean_change").loc[list(ARMS), list(depths)].to_numpy()
    verdict = df.pivot(index="arm", columns="test_depth", values="verdict").loc[list(ARMS), list(depths)].to_numpy()
    mark = np.vectorize(lambda v: "result" if v.startswith("result") else "candidate" if v == "candidate" else "")(verdict)
    last_step = df.groupby("arm").final_step.first()

    cmap = LinearSegmentedColormap.from_list("loss_gain", ["#B2182B", "#EF8A62", "#EFEFEF", "#67A9CF", "#2166AC"])
    lim = float(np.abs(mean).max())
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    im = ax.imshow(mean, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(len(ARMS)):
        for j in range(len(depths)):
            v, m = mean[i, j], mark[i, j]
            txt = f"{v:+.3f}" + {"result": "*", "candidate": " (c)", "": ""}[m]
            ax.text(j, i, txt, ha="center", va="center", fontsize=13,
                    fontweight="bold" if m == "result" else "normal",
                    color="white" if abs(v) > 0.55 * lim else "#1a1a1a")
    for i, a in enumerate(ARMS[:6]):  # outline the cells where training depth = test depth
        j = depths.index(int(a[1]))
        ax.add_patch(plt.Rectangle((j - 0.46, i - 0.46), 0.92, 0.92, fill=False, ec="black", lw=2.2,
                                   clip_on=False, zorder=3))
    ax.axhline(5.5, color="white", lw=5, zorder=2)
    ax.set_xticks(range(len(depths)), [f"depth {d}" for d in depths], fontsize=12)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Test depth (number of composed functions)", fontsize=12, labelpad=8)
    ax.set_yticks(range(len(ARMS)), [f"{ARM_LABEL[a]}  (step {last_step[a]})" for a in ARMS], fontsize=12)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("Change in greedy accuracy (final step minus step 0)", fontsize=11)
    cb.outline.set_visible(False)
    fig.suptitle("Training on shallow problems costs accuracy on deeper ones;\n"
                 "training on deep problems gains a little", fontsize=15, x=0.02, ha="left", y=1.04)
    cand = "(c): passes on seeds 0-2, not yet confirmed. " if (mark == "candidate").any() else ""
    fig.text(0.02, 0.08,
             "Cell: mean change over seeds (grid 5, A and C 4). Outlined: test depth = training depth.\n"
             "Bold with *: the change passes the rule against 0 (> 2 noise and > 2 se on seeds 0-2) and the later\n"
             f"seeds agree in sign. {cand}Tests: depth 2 = 450 problems; depths 3 and 4 = 3,450 each (these\n"
             "larger tests were added after the first results were seen: post-hoc); depth 5 = 1,950.\n"
             "A and C trained 250 steps on a mixed depth-2/depth-4 pool; the grid arms trained 100 steps.",
             fontsize=9.5, va="top", ha="left", color="#444444")
    save(fig, out, z2m.NAME)


def z3(out: Path) -> None:
    df = pd.read_csv(out / f"{z3m.NAME}.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharex=True)
    ylabels = {"mean_reward": "training reward (share of answers right)",
               "signal_frac": "share of groups with a signal\n(8 answers not all right or all wrong)"}
    titles = {"mean_reward": "Training reward", "signal_frac": "Groups with a signal (what GRPO learns from)"}
    for ax, c in zip(axes, z3m.COLS):
        for a in z3m.GRID_ARMS:
            d = df[df.arm == a]
            ax.fill_between(d.step, d[f"{c}_min"], d[f"{c}_max"], color=ARM_COLOR[a], alpha=0.18, lw=0)
            ax.plot(d.step, d[f"{c}_mean"], color=ARM_COLOR[a], lw=2, label=ARM_LABEL[a])
        ax.set_ylim(0, 1.02)
        ax.set_xlim(1, 100)
        ax.set_title(titles[c], fontsize=13)
        ax.set_xlabel("training step (64 prompts × 8 answers each)", fontsize=12)
        ax.set_ylabel(ylabels[c], fontsize=12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 0.0), fontsize=11)
    fig.suptitle("Too-easy problems run out of signal first; on hard problems the signal rises as the model improves\n"
                 "line = mean of 5 seeds, shaded = min to max over seeds (raw per-step values, no smoothing)",
                 fontsize=14, y=1.03)
    save(fig, out, z3m.NAME)


# Z4 error types: a color-blind safe set (checked with the dataviz validator) away from the arms' blue and orange;
# "other" is a neutral gray fold.
TYPE_COLOR = {"ok": "#00b894", "wrong_func": "#6a4ce2", "copy": "#ee7fac", "apply": "#f2a600", "other": "#9c9c9c"}
TYPE_LABEL = {"ok": "ok (all lines right)", "wrong_func": "wrong_func (wrong next node)",
              "copy": "copy (wrong arguments)", "apply": "apply (function applied wrong)", "other": "other"}
SHORT = {z4m.D: "D-mid (depth 2)", z4m.E: "E-mid (depth 4)", "base": "base (step 0)"}


def z4(out: Path) -> None:
    D, E, THIRDS, TYPES = z4m.D, z4m.E, z4m.THIRDS, z4m.TYPES
    dr = pd.read_csv(out / "z4_errors.csv")
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6), gridspec_kw={"width_ratios": [1.25, 1.1, 0.9], "wspace": 0.55})

    # (a) error-type mix: base, D-mid and E-mid at step 100, for depth 4 and depth 5.
    ax = axes[0]
    a_rows = dr[dr.panel == "a"]
    y, yt, ylab = 0.0, [], []
    for t, tname in z4m.FIG_TESTS.items():
        for arm in ("base", D, E):
            q = a_rows[(a_rows.test == t) & (a_rows.arm == arm)].set_index("key")
            left = 0.0
            for ty in TYPES:
                w = float(q.loc[ty, "mean"])
                ax.barh(y, w, left=left, height=0.72, color=TYPE_COLOR[ty], edgecolor="white", linewidth=1.5,
                        label=TYPE_LABEL[ty] if (y == 0) else None)
                if w >= 0.08:
                    ax.text(left + w / 2, y, f"{w:.0%}", ha="center", va="center", fontsize=9, color="#191919")
                left += w
            ok = q.loc["ok"]
            sp = "" if arm == "base" else f"\n±{ok['sd']:.1%}"
            ax.text(1.01, y, f"ok {ok['mean']:.1%}{sp}", va="center", fontsize=8.5, color="#444444")
            yt.append(y)
            ylab.append(f"{tname}: {SHORT[arm]}")
            y += 1
        y += 0.6
    ax.set_yticks(yt, ylab, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("share of test problems (step 100: mean of 5 seeds)")
    ax.set_title("(a) What goes wrong: the type of\n     the first wrong line", loc="left", fontsize=11, pad=18)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=2, fontsize=8.5)

    # (b) change in the step error rate by position in the chain, against the base.
    ax = axes[1]
    b_rows = dr[dr.panel == "b"]
    xs, xl = [], []
    for i, (t, tname) in enumerate(z4m.FIG_TESTS.items()):
        for j, third in enumerate(THIRDS):
            x0 = i * 3.6 + j
            xs.append(x0)
            xl.append(f"{third}\nthird")
            for k, arm in enumerate((D, E)):
                q = b_rows[(b_rows.test == t) & (b_rows.arm == arm) & (b_rows.key == third)].iloc[0]
                b = q["base"]
                xx = x0 + (k - 0.5) * 0.32
                real = str(q["real_vs_base"]) == "True"
                ax.errorbar(xx, 100 * (q["mean"] - b), yerr=[[100 * (q["mean"] - q["min"])], [100 * (q["max"] - q["mean"])]],
                            fmt="o", ms=8, color=ARM_COLOR[arm], mfc=ARM_COLOR[arm] if real else "white", mew=2,
                            ecolor=ARM_COLOR[arm], elinewidth=2, capsize=0)
        ax.text(i * 3.6 + 1, 1.0, tname, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=10)
    ax.axhline(0, color="#666666", lw=1)
    ax.set_xticks(xs, xl, fontsize=8.5)
    ax.set_ylabel("change in step error rate vs base (points)")
    ax.text(0.02, 0.02, "filled: change vs base is real by the\nproject's rule; hollow: within noise", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=8, color="#444444")
    ax.set_title("(b) Where it goes wrong: error rate of a step\n     reached with all earlier lines right", loc="left",
                 fontsize=11, pad=18)
    ax.grid(axis="x", visible=False)
    ax.legend([plt.Line2D([], [], marker="o", ms=8, ls="", color=ARM_COLOR[a]) for a in (D, E)], [SHORT[D], SHORT[E]],
              loc="upper left", fontsize=8.5)

    # (c) paired: problems fixed and broken per seed, against the base.
    ax = axes[2]
    c_rows = dr[dr.panel == "c"]
    for i, (t, tname) in enumerate(z4m.FIG_TESTS.items()):
        for k, arm in enumerate((D, E)):
            q = c_rows[(c_rows.test == t) & (c_rows.arm == arm)].set_index("key")
            xx = i + (k - 0.5) * 0.38
            for key, sign in (("fixed", 1), ("broken", -1)):
                r = q.loc[key]
                ax.bar(xx, sign * r["mean"], width=0.34, color=ARM_COLOR[arm], alpha=1.0 if sign > 0 else 0.45,
                       edgecolor="white", linewidth=1.5, label=SHORT[arm] if (i == 0 and sign > 0) else None)
                lo, hi = sorted((sign * r["min"], sign * r["max"]))
                ax.plot([xx, xx], [lo, hi], color="#333333", lw=1.2)
                ax.text(xx, sign * r["max"] + sign * 2, f"{r['mean']:.0f}", ha="center",
                        va="bottom" if sign > 0 else "top", fontsize=9)
    ax.axhline(0, color="#666666", lw=1)
    ax.margins(y=0.12)
    n4 = int(a_rows[a_rows.test == "E2:d4"]["n"].iloc[0])
    n5 = int(a_rows[a_rows.test == "E2d5+D5"]["n"].iloc[0])
    ax.set_xticks([0, 1], [f"depth 4\n({n4} problems)", f"depth 5\n({n5} problems)"])
    ax.set_ylabel("problems per seed:  broken (below)  |  fixed (above)")
    ax.set_title("(c) Problems fixed and broken\n     vs base, per seed", loc="left", fontsize=11, pad=18)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Deep problems fail on tracking the tree (next node, arguments). Depth-2 training makes the middle and late "
                 "steps fail more often,\ndepth-4 training less often (clear against the base at depth 5 only); "
                 "depth-4 training fixes more problems than it breaks, depth-2 training the reverse",
                 x=0.07, ha="left", y=1.1, fontsize=12.5)
    fig.text(0.07, -0.13, "Whiskers and ±: spread over the 5 seeds (min-max; ± = sd). Base = the shared step-0 model "
             "(one value). Depth 5 pools E2 depth 5 and D5.", fontsize=8.5, color="#444444")
    save(fig, out, "z4_errors")


def z4b(out: Path) -> None:
    D, E, FIRST_BINS = z4m.D, z4m.E, z4m.FIRST_BINS
    df = pd.read_csv(out / "z4b_first_error_position.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, (t, tname) in zip(axes, z4m.FIRST_ERROR_TESTS.items()):
        for k, arm in enumerate(("base", D, E)):
            q = df[(df.test == t) & (df.arm == arm)].set_index("key").loc[list(FIRST_BINS)]
            xx = np.arange(len(FIRST_BINS)) + (k - 1) * 0.27
            col = "#9c9c9c" if arm == "base" else ARM_COLOR[arm]
            ax.bar(xx, q["mean"], width=0.25, color=col, edgecolor="white", linewidth=1.5, label=SHORT[arm])
            if arm != "base":
                ax.vlines(xx, q["min"], q["max"], color="#333333", lw=1.2)
        n = int(df[(df.test == t) & (df.arm == "base")]["n"].iloc[0])
        ax.set_title(f"{tname} (base: {n} wrong answers)", fontsize=10.5, loc="left")
        ax.set_xticks(range(len(FIRST_BINS)), ["first\nthird", "middle\nthird", "last\nthird", "after the\nlast step"])
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("share of wrong answers")
    axes[0].legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Where the first wrong line falls in the chain, wrong answers only: almost unchanged by training",
                 x=0.06, ha="left", y=1.03, fontsize=12)
    fig.text(0.06, -0.06, "Step k of an n-step chain sits at (k + 0.5) / n. Whiskers: min-max over 5 seeds; base is "
             "one model. Step 100 for D-mid and E-mid.", fontsize=8.5, color="#444444")
    save(fig, out, "z4b_first_error_position")


def z5(out: Path) -> None:
    df = pd.read_csv(out / f"{z5m.NAME}.csv")
    df = df[df.test == z5m.DRAWN].set_index("arm")
    drawn = {a: ({int(s): float(v) for s, v in (p.split(":") for p in df.loc[a, "change_by_seed"].split(";"))},
                 float(df.loc[a, "mean_change"]), df.loc[a, "verdict"]) for a in ARMS}
    last_step = df.final_step
    start = float(df.start_step_score.iloc[0])

    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    ys = {a: len(ARMS) - 1 - i + (0.4 if i < 6 else 0) for i, a in enumerate(ARMS)}  # a gap above A and C
    ax.axvline(0, color="#555555", lw=1.2, zorder=1)
    xmax = max(abs(v) for x, _, _ in drawn.values() for v in x.values())
    for a in ARMS:
        x, m, verdict = drawn[a]
        y = ys[a]
        ax.scatter(list(x.values()), [y] * len(x), s=70, color=ARM_COLOR[a], edgecolor="white", lw=1.5, zorder=3)
        ax.plot([m, m], [y - 0.3, y + 0.3], color="black", lw=2.5, zorder=4)
        res = verdict.startswith("result")
        cand = verdict == "candidate"
        ax.text(1.02, y, f"{m:+.3f}" + ("*" if res else " (c)" if cand else ""), transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=12, fontweight="bold" if res else "normal")
    ax.text(1.02, len(ARMS) + 0.1, "mean", transform=ax.get_yaxis_transform(), ha="left", fontsize=11,
            color="#444444")
    ax.set_yticks([ys[a] for a in ARMS], [f"{ARM_LABEL[a]}  (step {last_step[a]})" for a in ARMS], fontsize=12)
    ax.set_xlim(-1.15 * xmax, 1.15 * xmax)
    ax.set_ylim(-0.6, len(ARMS) - 0.1)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Change in step score at depth 5 (correct leading steps per problem, final step minus step 0)",
                  fontsize=11)
    fig.suptitle("Partial credit at depth 5: depth-2 training loses correct steps;\n"
                 "depth-4 training and the p(1-p) sampler gain them", fontsize=15, x=0.02, ha="left", y=1.03)
    cand = "(c): passes on seeds 0-2, not yet confirmed. " if any(v[2] == "candidate" for v in drawn.values()) else ""
    fig.text(0.02, -0.01,
             f"Test: E2 depth 5 and D5 pooled (1,950 problems); at step 0 the model writes {start:.2f} correct "
             f"steps per\nproblem before its first error, but solves only about 2% of them. Dots: seeds; black tick: "
             f"mean.\nBold with *: the change passes the rule against 0 (> 2 noise and > 2 se on seeds 0-2) and the "
             f"later seeds\nagree in sign; se = sd / sqrt(n) of the per-problem scores at the final step. {cand}"
             f"A and C trained 250\nsteps on a mixed depth-2/depth-4 pool; the grid arms trained 100 steps.",
             fontsize=9.5, va="top", ha="left", color="#444444")
    save(fig, out, z5m.NAME)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(ROOT / "figures/depth-passrate-grid"),
                    help="folder with the CSV files; the figures are written there too")
    out = Path(ap.parse_args().dir)
    plot_style()
    for draw in (z1, z2, z3, z4, z4b, z5):
        draw(out)


if __name__ == "__main__":
    main()
