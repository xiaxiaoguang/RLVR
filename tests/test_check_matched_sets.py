"""scripts/check_matched_sets.py on tiny synthetic tree-v1 sets: one pass and several failures."""
import importlib.util
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlvr.config import load_config, task_and_splits  # noqa: E402

_spec = importlib.util.spec_from_file_location("check_matched_sets", ROOT / "scripts" / "check_matched_sets.py")
CM = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CM)

TASK, SPLITS = task_and_splits(load_config(ROOT / "configs" / "tasks" / "tree_v1.yaml"))


def make_sets():
    """Two sets (depth 2 and depth 3), one problem per input length each, and their labels."""
    rng = random.Random(0)
    sets = {name: pd.DataFrame([SPLITS.sample("rl", d, rng, str_len=n).to_dict() for n in TASK.str_lens])
            for name, d in (("D", 2), ("E", 3))}
    pids = pd.concat(sets.values()).pid
    labels = pd.DataFrame({"pid": pids, "skippable": False, "p_hat": 0.5, "p_hat_relabel": 0.45, "source": "pilot"})
    return sets, labels


def failed(rep):
    return {c["check"] for c in rep["checks"] if not c["pass"]}


def test_pass_and_report():
    sets, labels = make_sets()
    rep = CM.check(sets, labels, set(), (0.4, 0.6), TASK)
    assert rep["pass"] and not failed(rep)
    r = rep["sets"]["E"]
    assert r["n"] == 5 and r["by_depth"] == {3: 5} and r["by_str_len"] == {n: 1 for n in TASK.str_lens}
    assert r["by_source"] == {"pilot": 5} and r["mean_p_hat_relabel"] == 0.45 and r["std_p_hat"] == 0.0
    p = TASK.from_dict(sets["E"].iloc[0].to_dict())
    tok = TASK.tokenizer()
    assert len(tok.encode(TASK.format_prompt(p))) == len(TASK.format_prompt(p))  # one token per character
    assert r["mean_target_tokens"] > r["mean_prompt_tokens"] > 0
    assert "| n | 5 | 5 |" in CM.markdown(rep)


def test_failures():
    sets, labels = make_sets()
    e_pid = sets["E"].pid.iloc[0]
    # a pid of E also in D, so D has 6 problems and a length count that differs from E's
    bad = {"D": pd.concat([sets["D"], sets["E"].iloc[[0]]], ignore_index=True), "E": sets["E"]}
    assert failed(CM.check(bad, labels, set(), (0.4, 0.6), TASK)) == {
        "same n", "same length counts", "no pid in two sets"}
    twice = {"D": pd.concat([sets["D"].iloc[1:], sets["D"].iloc[[1]]], ignore_index=True), "E": sets["E"]}
    assert "no pid twice in a set" in failed(CM.check(twice, labels, set(), (0.4, 0.6), TASK))
    assert failed(CM.check(sets, labels, {e_pid}, (0.4, 0.6), TASK)) == {"no pid in the eval sets"}
    lab = labels.copy()
    lab.loc[lab.pid == e_pid, "skippable"] = True
    lab.loc[lab.pid == sets["D"].pid.iloc[0], "p_hat_relabel"] = 0.61
    lab.loc[lab.pid == sets["D"].pid.iloc[1], "p_hat_relabel"] = float("nan")  # not relabelled
    rep = CM.check(sets, lab, set(), (0.4, 0.6), TASK)
    assert failed(rep) == {"none skippable", "p_hat_relabel in [0.4, 0.6]"}
    assert {c["check"]: c["detail"] for c in rep["checks"]}["p_hat_relabel in [0.4, 0.6]"] == {"D": 2}
    rep = CM.check(sets, labels[labels.pid != e_pid], set(), (0.4, 0.6), TASK)
    assert failed(rep) == {"every pid in the labels"}
