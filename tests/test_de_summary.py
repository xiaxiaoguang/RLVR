"""scripts/de_summary.py on hand-made run directories: 2 baseline arms + 1 treatment arm, 3 seeds each.

The expected means, pooled std and verdicts below are worked out by hand from the numbers in make_run."""
import importlib.util
import json
import math
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlvr.io import write_jsonl  # noqa: E402

_spec = importlib.util.spec_from_file_location("de_summary", ROOT / "scripts" / "de_summary.py")
DS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(DS)

A, B, T = "de_d2L_500", "de_d2H_500", "de_d4H_500"
STEPS = 500
# change of E2 accuracy, E3 step score and E4 accuracy per seed (step 0 -> final)
E2 = {A: [0.01, 0.02, 0.03], B: [0.00, 0.02, 0.04], T: [0.10, 0.11, 0.12]}
E3 = {A: [0.1, 0.2, 0.3], B: [0.2, 0.2, 0.2], T: [0.15, 0.25, 0.35]}
E4 = {A: [0.05, 0.06, 0.07], B: [0.05, 0.06, 0.07], T: [-0.05, -0.04, -0.03]}


def eval_rows(step, e2, e3, e4, final):
    rows = []
    for s in ("E1", "E2", "E3", "E4", "probe"):
        acc = 0.3 + {"E2": e2, "E4": e4}.get(s, 0.0)
        score = 1.0 + (e3 if s == "E3" else 0.0)
        rows.append({"step": step, "eval_set": s, "depth": "all", "group": "all", "n": 100, "greedy_acc": acc,
                     "step_score": score, "step_frac": 0.4})
    for d in (2, 3, 4, 5):
        for g, n in (("H", 100), ("L", 50)):
            acc = 0.3 + (0.06 if final and (d, g) == (5, "H") else 0) + (0.09 if final and (d, g) == (2, "H") else 0)
            rows.append({"step": step, "eval_set": "E2", "depth": d, "group": g, "n": n, "greedy_acc": acc,
                         "step_score": 1.0, "step_frac": 0.4})
        # rows that must not enter the pooled accuracies
        rows.append({"step": step, "eval_set": "E2", "depth": d, "group": "all", "aggregation": "depth", "n": 150,
                     "greedy_acc": 0.99, "step_score": 1.0, "step_frac": 0.4})
        rows.append({"step": step, "eval_set": "E2", "depth": d, "group": "all", "aggregation": "structure",
                     "n_ops": d, "n": 7, "greedy_acc": 0.01, "step_score": 1.0, "step_frac": 0.4})
    return rows


def make_run(root, arm, seed, i, finished=True, low_signal=True):
    d = root / f"rl-m-{arm}-G8-s{seed}"
    d.mkdir(parents=True)
    (d / "run_config.yaml").write_text(yaml.safe_dump({"env": {"gpu": "TestGPU"}}))
    write_jsonl(d / "eval.jsonl", eval_rows(0, 0, 0, 0, False) + eval_rows(STEPS, E2[arm][i], E3[arm][i], E4[arm][i], True))
    write_jsonl(d / "metrics.jsonl", [
        {"step": s, "mean_reward": 0.7 if 91 <= s <= 100 else 0.5,
         "signal_frac": 0.05 if (100 <= s < 200 or (low_signal and s >= 400)) else 0.5, "mean_len": 100.0 + i}
        for s in range(1, STEPS + 1)])
    if finished:
        (d / "summary.json").write_text(json.dumps({
            "run_name": d.name, "model_id": "m", "dataset": arm, "seed": seed, "steps": STEPS,
            "minutes": 60.0, "eval_minutes": 10.0, "git_commit": "abc"}))
    return d


def args(dirs, out=None):
    a = [str(d) for d in dirs] + ["--baseline-arms", A, B, "--treatment-arm", T]
    return a + (["--out-dir", str(out)] if out else [])


def test_tables_and_verdicts(tmp_path):
    dirs = [make_run(tmp_path, arm, seed, i, low_signal=not (arm == B and i == 0))
            for arm in (A, B, T) for i, seed in enumerate((0, 1, 2))]
    dirs.append(make_run(tmp_path, A, 3, 0, finished=False))
    out = DS.main(args(dirs, tmp_path / "out"))
    assert out["unfinished"] == [str(dirs[-1])] and out["n_by_arm"] == {A: 3, B: 3, T: 3}
    runs = out["runs"].set_index("run")
    r = runs.loc[f"rl-m-{T}-G8-s1"]
    assert r.E2_acc == pytest.approx(0.11) and r.E3_step_score == pytest.approx(0.25)
    assert r["E2_d5_acc"] == pytest.approx(100 * 0.06 / 150)      # pooled over groups by n
    assert r["E2_d2-4_acc"] == pytest.approx(100 * 0.09 / 450)    # depths 2-4 pooled by n
    assert r.E1_acc == 0 and r.probe_step_frac == 0
    assert r.reward_w1 == 0.5 and r.reward_w100 == pytest.approx(0.7) and r.reward_w250 == 0.5
    assert r.signal_w100 == pytest.approx((0.5 * 9 + 0.05) / 10)
    # signal 0.05 from step 400: the 25-step mean first drops below 0.10 at step 422 and stays there;
    # the dip at steps 100-199 recovers, so it does not count
    assert r.signal_low_from == 422 and r.mean_len == 101.0 and r.gpu == "TestGPU"
    assert pd.isna(runs.loc[f"rl-m-{B}-G8-s0"].signal_low_from)

    st = out["arms"].set_index(["measure", "arm"])
    assert st.loc[("E2_acc", B)].n == 3 and st.loc[("E2_acc", B)]["mean"] == pytest.approx(0.02)
    assert st.loc[("E2_acc", B)].sd == pytest.approx(0.02) and st.loc[("E2_acc", B)]["max"] == pytest.approx(0.04)
    assert st.loc[("signal_low_from", B)].n == 2  # one B run never gets low

    vd = out["verdicts"].set_index(["baseline", "measure"])
    v = vd.loc[(A, "E2_acc")]
    noise = math.sqrt((2 * 0.0001 + 2 * 0.0004 + 2 * 0.0001) / 6)
    assert v.noise == pytest.approx(noise) and v["diff"] == pytest.approx(0.09)
    assert v.ratio == pytest.approx(0.09 / noise) and v.verdict == "E higher"
    assert v.welch_df == pytest.approx(4) and v.welch_lo == pytest.approx(0.09 - 2.776445 * math.sqrt(2e-4 / 3), abs=1e-6)
    v = vd.loc[(B, "E3_step_score")]
    assert v.noise == pytest.approx(math.sqrt(0.04 / 6)) and v["diff"] == pytest.approx(0.05)
    assert v.verdict == "no difference"
    assert vd.loc[(A, "E4_acc")].verdict == "E lower" and vd.loc[(B, "E4_acc")].noise == pytest.approx(0.01)
    assert vd.loc[(A, "E1_acc")].verdict == "no difference" and vd.loc[(A, "E1_acc")].ratio == 0
    for f in ("de_summary.md", "de_runs.csv", "de_arms.csv", "de_verdicts.csv", "de_curves.png"):
        assert (tmp_path / "out" / f).stat().st_size > 0
    assert "Unequal" not in (tmp_path / "out" / "de_summary.md").read_text()


def test_unequal_and_too_few_runs(tmp_path, capsys):
    dirs = [make_run(tmp_path, arm, seed, i) for arm in (A, B) for i, seed in enumerate((0, 1, 2))]
    dirs.append(make_run(tmp_path, T, 0, 0))
    out = DS.main(args(dirs))
    text = capsys.readouterr().out
    assert out["verdicts"] is None and "No verdict possible" in text and "Unequal numbers" in text
    assert len(out["runs"]) == 7
    dirs.append(make_run(tmp_path, T, 1, 1))
    out = DS.main(args(dirs[:5] + dirs[6:]))  # A 3, B 2, T 2
    assert out["verdicts"] is not None and "Unequal numbers" in capsys.readouterr().out
    assert out["verdicts"].n_baseline.tolist().count(2) == len(DS.OUTCOMES)  # the B rows


def test_jobs_and_wrong_arm(tmp_path):
    dirs = [make_run(tmp_path, arm, seed, i) for arm in (A, B, T) for i, seed in enumerate((0, 1))]
    (tmp_path / "jobs.json").write_text(json.dumps([{"run_dir": str(x)} for x in dirs]))
    out = DS.main(["--jobs", str(tmp_path / "jobs.json"), "--baseline-arms", A, B, "--treatment-arm", T])
    assert out["n_by_arm"] == {A: 2, B: 2, T: 2}
    with pytest.raises(SystemExit, match="not one of"):
        DS.main([str(x) for x in dirs] + ["--baseline-arms", A, "--treatment-arm", T])
