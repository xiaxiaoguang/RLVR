"""Step 0, the check of the old D-vs-E checkpoints: the rise of the pass rate on new problems against the rise on training problems.

    .venv/bin/python experiments/depth-passrate-grid/analysis/step0_analysis.py   (from the repo root)

Reads runs/tree-v1/step0/ (made by step0.sh with scripts/score_files.py). For each D-vs-E arm and seed it prints
the base and trained pass rate on the arm's new problems and on its 200 training problems, the two rises
(trained minus base, on the same problems) and their ratio; then the means for each arm and the plan's rule
(the mean of D-H and E: is the rise on new problems more than half of the rise on training problems?).
It stops if a result's weights SHA256 differs from the lists in runs/tree-v1/step0/expected_*.sha256.
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
B = ROOT / "runs/tree-v1/step0"
M = "pt-tree-mix-cf0.0035-s0"
exp = {l.split()[1]: l.split()[0] for f in ("expected_ckpt.sha256", "expected_base.sha256") for l in open(B / f)}
base = pd.read_parquet(B / "base/pass_rates.parquet")
assert json.load(open(B / "base/meta.json"))["weights_sha256"] == exp[f"checkpoints/tree-v1/{M}/model.safetensors"]
bp = base.set_index(["file", "pid"]).p_hat
rows = []
for a in ("de_d2L_500", "de_d2H_500", "de_d4H_500"):
    for s in range(5):
        d = B / f"{a}-s{s}"
        m = json.load(open(d / "meta.json"))
        assert m["weights_sha256"] == exp[f"runs/tree-v1/rl-{M}-{a}-G8-s{s}-st150/ckpt/step-150/model.safetensors"], d
        assert m["k"] == 8 and m["temperature"] == 1.0
        t = pd.read_parquet(d / "pass_rates.parquet")
        r = {"arm": a, "seed": s}
        for kind in ("new", "train200"):
            x = t[t.file == f"{a}_{kind}"]
            b = bp.loc[f"{a}_{kind}"].loc[x.pid].to_numpy()
            r |= {f"n_{kind}": len(x), f"base_{kind}": b.mean(), f"trained_{kind}": x.p_hat.mean(),
                  f"rise_{kind}": x.p_hat.mean() - b.mean()}
        rows.append(r)
R = pd.DataFrame(rows)
R["ratio"] = R.rise_new / R.rise_train200
pd.set_option("display.width", 250)
pd.set_option("display.float_format", "{:.3f}".format)
print(R.to_string(index=False))
g = R.groupby("arm")[["base_new", "trained_new", "rise_new", "base_train200", "trained_train200", "rise_train200", "ratio"]].mean()
g["sd_rise_new"] = R.groupby("arm").rise_new.std()
print(g.to_string())
dh, e = g.loc["de_d2H_500"], g.loc["de_d4H_500"]
print("rule, mean of D-H and E: rise on new %.3f, rise on training %.3f, half of that %.3f" % (
    (dh.rise_new + e.rise_new) / 2, (dh.rise_train200 + e.rise_train200) / 2, (dh.rise_train200 + e.rise_train200) / 4))
rng = np.random.default_rng(0)
for a in ("de_d2H_500", "de_d4H_500"):  # sampling error over the new problems, pass rates averaged over the seeds
    ts = [pd.read_parquet(B / f"{a}-s{s}/pass_rates.parquet") for s in range(5)]
    pid = ts[0][ts[0].file == a + "_new"].pid
    d = np.mean([t[t.file == a + "_new"].set_index("pid").p_hat.loc[pid] for t in ts], axis=0) - bp.loc[a + "_new"].loc[pid].to_numpy()
    lo, hi = np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)], [2.5, 97.5])
    print(f"{a}: rise on new problems {d.mean():.3f}, bootstrap 95% interval over problems {lo:.3f} to {hi:.3f}")
