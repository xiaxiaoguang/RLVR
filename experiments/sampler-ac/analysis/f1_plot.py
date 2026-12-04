"""Draw the F1 figures of figures/sampler-ac/ from their CSV files. It needs no run folders.

    .venv/bin/python experiments/sampler-ac/analysis/f1_plot.py [--dir figures/sampler-ac]

f1_mixed_depth.py reads the runs and writes the CSV files; its header says what the numbers mean. This script holds
only the drawing code and writes <name>.png and <name>.pdf beside each CSV:
  f1_cumulative_gain    gain on M1r against the same-depth signal groups so far, depth 2 and depth 4, A and C (mean of
                        4 seeds, thin lines = single seeds). Dashed: the Z1 line of the grid at step 100, read from
                        figures/depth-passrate-grid/z1_gain_vs_signal.csv.
  f1_sensitivity        the depth-4 rate implied by an assumed cross-effect of depth-2 signals on depth-4 accuracy
                        (step 0 to 100), against the depth-2 rate; shaded: what the grid measured.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from rlvr.analysis import ARM_COLOR, ARM_LABEL, plot_style  # noqa: E402
from rlvr.config import ROOT  # noqa: E402

Z1_CSV = ROOT / "figures/depth-passrate-grid/z1_gain_vs_signal.csv"
Z1_STEP = 100


def save(fig, out: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {out}/{name}.png, .pdf")


def cumulative(out: Path) -> None:
    df = pd.read_csv(out / "f1_cumulative_gain.csv")
    df = df[df.measure == "M1r"]
    z1 = pd.read_csv(Z1_CSV)
    slope = {d: float(g.slope_depth.iloc[0]) for d, g in z1[z1.step == Z1_STEP].groupby("depth")}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, d in zip(axes, (2, 4)):
        g = df[df.depth == d]
        ax.axhline(0, color="0.4", lw=0.8)
        xmax = g.signals_same.max() / 1000
        ax.plot([0, xmax], [0, slope[d] * xmax * 1000], ls="--", color="0.2", lw=1.6)
        ax.text(0.03, 0.97, f"dashed: grid (Z1), {slope[d] * 1000:.3f} per 1k", transform=ax.transAxes,
                fontsize=10, va="top", ha="left", color="0.2")
        for arm in ("A", "C"):
            ga = g[g.arm == arm]
            for _, gs in ga.groupby("seed"):
                ax.plot(gs.signals_same / 1000, gs.change, color=ARM_COLOR[arm], lw=0.8, alpha=0.35)
            m = ga.groupby("step")[["signals_same", "change"]].mean()
            ax.plot(m.signals_same / 1000, m.change, color=ARM_COLOR[arm], lw=2.5, marker="o", ms=4)
            for S in (100, 250):
                ax.annotate(f"step {S}", (m.signals_same[S] / 1000, m.change[S]), textcoords="offset points",
                            xytext=(-10, 9) if arm == "A" else (4, -15), fontsize=9, color=ARM_COLOR[arm])
        ax.set_xlim(0, xmax * 1.25)
        ax.set_title(f"depth {d}: its 3 cell tests (M1r)", fontsize=13)
        ax.set_xlabel(f"depth-{d} signal groups so far (thousands)", fontsize=12)
    axes[0].set_ylabel("change in accuracy since step 0", fontsize=12)
    handles = [Line2D([], [], color=ARM_COLOR[a], lw=2.5, marker="o", ms=4, label=f"{ARM_LABEL[a]} (mean of 4 seeds)")
               for a in ("A", "C")] + [Line2D([], [], ls="--", color="0.2", label="grid runs, one depth each (Z1)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=11)
    fig.suptitle("Mixed runs: depth 2 gains like the grid early on, depth 4 first loses\n"
                 "(the same model also trains on depth 2, so the depth-4 line is not the value of a depth-4 signal)",
                 fontsize=13, y=1.03)
    save(fig, out, "f1_cumulative_gain")


def sensitivity(out: Path) -> None:
    df = pd.read_csv(out / "f1_sensitivity.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, measure in zip(axes, ("M1r", "E2")):
        g = df[df.measure == measure].set_index("arm")
        lo, hi = float(g.grid_cross_min.iloc[0]), float(g.grid_cross_max.iloc[0])
        own_lo, own_hi = float(g.grid_own_d4_min.iloc[0]), float(g.grid_own_d4_max.iloc[0])
        x = np.linspace(1.4 * lo, 0.25 * abs(lo), 50)
        ax.axvspan(lo, hi, color="#CC79A7", alpha=0.18, lw=0)
        ax.axhspan(own_lo, own_hi, color="#E69F00", alpha=0.25, lw=0)
        ax.axhline(0, color="0.4", lw=0.8)
        ax.axvline(0, color="0.4", lw=0.8)
        for arm in ("A", "C"):
            r = g.loc[arm]
            ax.plot(x, (r.gain_d4 - x * r.N2_k) / r.N4_k, color=ARM_COLOR[arm], lw=2.5)
            ax.axhline(r.rate_d2, color=ARM_COLOR[arm], lw=1.5, ls="--")
            ax.plot(r.breakeven_x, r.rate_d2, "o", ms=9, color=ARM_COLOR[arm], mec="white", mew=1.5, zorder=5)
        ax.set_xlim(x[0], x[-1])
        ax.set_title("cell tests (M1r)" if measure == "M1r" else "E2 test", fontsize=13)
        ax.set_xlabel("assumed change in depth-4 accuracy\nper 1,000 depth-2 signal groups", fontsize=11)
    axes[0].set_ylabel("implied change in depth-4 accuracy\nper 1,000 depth-4 signal groups", fontsize=11)
    handles = ([Line2D([], [], color=ARM_COLOR[a], lw=2.5, label=f"{a}: implied depth-4 value") for a in ("A", "C")]
               + [Line2D([], [], color="0.3", lw=1.5, ls="--", label="depth-2 value (same color)"),
                  Line2D([], [], ls="", marker="o", color="0.3", ms=8, label="break-even: claim 1 holds right of it"),
                  Patch(color="#CC79A7", alpha=0.3, label="grid: depth-2 arms' effect on depth 4"),
                  Patch(color="#E69F00", alpha=0.4, label="grid: depth-4 arms' own value")])
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=10.5)
    fig.suptitle("Is a depth-4 signal worth less in mixed runs? It depends on an effect these runs cannot measure\n"
                 "(steps 0 to 100, mean of 4 seeds per sampler; inside the grid's range of that effect, it mostly "
                 "flips)",
                 fontsize=13, y=1.03)
    save(fig, out, "f1_sensitivity")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(ROOT / "figures/sampler-ac"))
    out = Path(ap.parse_args().dir)
    plot_style()
    cumulative(out)
    sensitivity(out)


if __name__ == "__main__":
    main()
