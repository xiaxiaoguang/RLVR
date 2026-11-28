"""Gate checks (rlvr/gate.py) and p_label=relabel in build_dataset.py, on synthetic tables.
No model or GPU needed. Run: python tests/test_gate.py (or pytest)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlvr import gate as G  # noqa: E402
from rlvr.config import load_config  # noqa: E402
from rlvr.difficulty import in_p_range  # noqa: E402

_spec = importlib.util.spec_from_file_location("build_dataset", ROOT / "scripts" / "build_dataset.py")
BD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BD)

GC = load_config()["gate"]
LC = load_config()["label"]


def raises(exc, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except exc as e:
        return str(e)
    raise AssertionError(f"expected {exc.__name__}")


def e1_rows(correct_per_func: list[int], n: int = 50) -> list[dict]:
    rows = [{"depth": "all", "group": "all", "n": n * len(correct_per_func),
             "greedy_acc": sum(correct_per_func) / (n * len(correct_per_func))}]
    rows += [{"depth": 1, "group": "H", "func": f"F{i:02d}", "n": n, "greedy_acc": c / n}
             for i, c in enumerate(correct_per_func)]
    return rows


def test_depth1_wilson():
    ok = G.depth1_greedy(e1_rows([50] * 22 + [48, 48]), GC)  # two functions at 96%: noise at n=50
    assert ok["pass"] and not ok["funcs_below_min"], ok
    bad = G.depth1_greedy(e1_rows([50] * 23 + [47]), GC)  # 94%: upper bound < 0.98
    assert not bad["pass"] and list(bad["funcs_below_min"]) == ["F23"], bad
    low = G.depth1_greedy(e1_rows([48] * 24), GC)  # every function at 96%: overall 0.96 < 0.98
    assert not low["pass"] and not low["funcs_below_min"]


def pool_frame(n_per_len: dict, depth=2, group="L", p=0.5, start=0) -> pd.DataFrame:
    rows, i = [], start
    for ln, n in n_per_len.items():
        for _ in range(n):
            rows.append({"pid": f"p{i}", "depth": depth, "group": group, "str_len": ln, "p_hat": p,
                         "funcs": [0, 1][:depth], "origin": "base"})
            i += 1
    return pd.DataFrame(rows)


def test_matched_cells_per_length():
    lens = {6: 150, 7: 150, 8: 150, 9: 150, 10: 50}  # 650 in range, but length 10 has only 50
    pool = pd.concat([pool_frame(lens), pool_frame({L: 150 for L in range(6, 11)}, 4, "H", start=10_000)])
    r = G.matched_cells(pool, GC)
    assert r["cells"]["d4-H"]["pass"] and not r["cells"]["d2-L"]["pass"] and not r["pass"]
    assert r["cells"]["d2-L"]["n_in_range"] == 650 and r["cells"]["d2-L"]["n_in_range_by_len"][10] == 50
    # relabelled cells are judged on p_hat_relabel, not on the first pass
    pool = pd.concat([pool_frame({L: 150 for L in range(6, 11)}),
                      pool_frame({L: 150 for L in range(6, 11)}, 4, "H", start=10_000)])
    pool["p_hat_relabel"] = np.where(pool.depth == 2, 0.8, 0.5)
    r = G.matched_cells(pool, GC, LC["relabel_cells"])
    assert r["cells"]["d2-L"]["p_col"] == "p_hat_relabel" and r["cells"]["d2-L"]["n_in_range"] == 0
    assert r["cells"]["d4-H"]["pass"]


def test_relabel_mask_and_attach():
    pool = pd.DataFrame({"pid": ["a", "b", "c", "d"], "depth": [2, 2, 4, 3], "group": ["L", "L", "H", "H"],
                         "p_hat": [0.5, 0.9, 0.31, 0.5]})
    m = G.relabel_mask(pool, LC)
    assert m.tolist() == [True, False, True, False]  # b: outside the screen; d: d3-H not relabelled
    again = pd.DataFrame({"pid": ["a", "c"], "n_correct": [30, 20], "k": [64, 64], "p_hat": [30 / 64, 20 / 64],
                          "ci_lo": [0.3, 0.2], "ci_hi": [0.6, 0.4]})
    out = G.attach_relabel(pool, m, again)
    assert out.p_hat_relabel.isna().tolist() == [False, True, False, True] and out.k_relabel[0] == 64
    raises(ValueError, G.attach_relabel, pool, m, again.iloc[::-1])
    assert G.attach_relabel(pool, np.zeros(4, bool), None).p_hat_relabel.isna().all()
    assert not G.relabel_mask(pool, {**LC, "relabel_k": 0}).any()


def test_final_loss_and_verdict():
    metrics = [{"step": 9000, "loss": 3e-5, "loss_d1": 1e-5, "loss_d3": 5e-3},
               {"step": 9500, "loss": 2e-5, "loss_d1": 1e-5, "loss_d2": 1e-4}]  # no d3 in the last row
    fl = G.final_loss(metrics, GC)
    assert fl["value"] == 2e-5 and fl["by_depth"] == {"d3": 5e-3} and fl["pass"]
    assert G.final_loss(metrics, GC, ckpt_step=100) is None
    checks = {"depth1_greedy": {"pass": True}, "spread": {"pass": False}, "final_loss": {"pass": False}}
    v = G.verdict(checks, ["depth1_greedy", "matched_cells"])
    assert v == {"pass": True, "warnings": ["spread", "final_loss"], "not_run": ["matched_cells"]}
    assert not G.verdict(checks, GC["hard_checks"])["pass"]


def test_level_configs():
    for lv in ("weak", "strong"):
        g = load_config(f"configs/pretrain/{lv}.yaml")["gate"]
        assert g["hard_checks"] == ["depth1_greedy"] and g["target"]["depth"] in (3, 4)
    for lv, hard in (("mid", ["depth1_greedy", "spread", "matched_cells"]),
                     ("midbal", ["depth1_greedy", "spread"])):
        cfg = load_config(f"configs/pretrain/{lv}.yaml")
        assert cfg["gate"]["hard_checks"] == hard
        assert cfg["gate"]["spread_depths"] == [2, 3, 4]
        G.check_config(cfg["gate"], cfg["label"])
    assert "unknown" in raises(ValueError, G.check_config, {**GC, "hard_checks": ["spred"]}, LC)
    cells = GC["matched_cells"] + [{"depth": 3, "group": "L"}]
    assert "relabel_cells" in raises(ValueError, G.check_config, {**GC, "matched_cells": cells}, LC)
    calib = pd.DataFrame({"depth": [3, 3, 4], "p_hat": [0.05, 0.15, 0.9]})
    assert G.target(calib, {"target": {"depth": 3, "p_range": [0.05, 0.2]}})["pass"]
    assert G.target(calib, {"target": None}) is None


def test_in_p_range_nan():
    p = [0.5, float("nan"), 0.1]
    assert in_p_range(p, "0.4-0.6").tolist() == [True, False, False]
    assert in_p_range(p, [0.0, 0.2]).tolist() == [False, False, True]


def synthetic_pool_and_labels(seed=0):
    """d2-L candidates, 200 per length; first-pass p_hat and an independent relabel."""
    rng = np.random.default_rng(seed)
    pool = pool_frame({L: 200 for L in range(6, 11)}).drop(columns="p_hat")  # candidates carry no p
    labels = pool[["pid"]].copy()
    labels["p_hat"] = rng.choice([0.2, 0.5, 0.65], size=len(pool))
    labels["n_correct"], labels["k"], labels["ci_lo"], labels["ci_hi"] = 0, 32, 0.0, 1.0
    screened = (labels.p_hat >= 0.3) & (labels.p_hat <= 0.7)
    labels["p_hat_relabel"] = np.where(screened, np.where(rng.random(len(pool)) < 0.5, 0.5, 0.7), np.nan)
    for c in ("n_correct_relabel", "k_relabel", "ci_lo_relabel", "ci_hi_relabel"):
        labels[c] = np.where(screened, 1.0, np.nan)
    return pool, labels


def test_build_dataset_relabel():
    pool, labels = synthetic_pool_and_labels()
    spec = {"name": "t", "n": 200, "seed": 0, "cells": [{"depth": 2, "group": "L", "p_bin": "0.4-0.6", "frac": 1.0}],
            "match_covariates": ["str_len"], "pool_origin": ["base"]}
    first = BD.build(spec, pool, labels)
    assert len(first) == 200 and "p_hat_relabel" not in first and (first.p_hat == 0.5).all()
    out = BD.build({**spec, "p_label": "relabel"}, pool, labels)
    assert len(out) == 200 and (out.p_hat_relabel == 0.5).all()
    assert out.str_len.value_counts().to_dict() == {L: 40 for L in range(6, 11)}  # whole-pool proportions
    s = BD.summarize(out)
    assert s["mean_p_relabel"] == 0.5 and "mean_p" in s
    # a short stratum names the covariate value
    short = labels.copy()
    short.loc[pool.str_len.to_numpy() == 10, "p_hat_relabel"] = np.nan
    msg = raises(BD.SpecError, BD.build, {**spec, "p_label": "relabel"}, pool, short)
    assert "'str_len': 10" in msg and "need 40" in msg, msg
    no_relabel = labels.drop(columns=list(G.RELABEL_COLS.values()))
    assert "relabel_k" in raises(BD.SpecError, BD.build, {**spec, "p_label": "relabel"}, pool, no_relabel)
    raises(BD.SpecError, BD.validate_spec, {**spec, "p_label": "second"})


def test_build_dataset_exclude_skippable():
    pool, labels = synthetic_pool_and_labels()
    labels["skippable"] = np.arange(len(labels)) % 4 == 0
    labels["source"] = np.where(np.arange(len(labels)) % 2 == 0, "pilot", "ext")
    spec = {"name": "t", "n": 100, "seed": 0, "cells": [{"depth": 2, "group": "L", "p_range": [0.4, 0.6], "frac": 1.0}],
            "match_covariates": ["str_len"], "pool_origin": ["base"], "p_label": "relabel"}
    plain = BD.build(spec, pool, labels)
    assert "skippable" not in plain and "source" in plain
    assert plain.pid.isin(labels.pid[labels.skippable]).any()  # off: skippable problems stay eligible
    assert plain.equals(BD.build(spec, pool, labels.drop(columns="skippable")))  # off: the column changes nothing
    out = BD.build({**spec, "exclude_skippable": True}, pool, labels)
    assert len(out) == 100 and not out.skippable.any()
    assert out.str_len.value_counts().to_dict() == {L: 20 for L in range(6, 11)}  # whole-pool proportions
    n_skip = int(((labels.p_hat_relabel == 0.5) & labels.skippable).sum())
    s = BD.summarize(out)
    assert s["n_skippable_excluded_by_cell"] == [n_skip] and n_skip > 0
    assert s["by_source"] == out.source.value_counts().to_dict() and sum(s["by_source"].values()) == 100
    # skippable taken from the pool rows when they have it: same draws
    from_pool = BD.build({**spec, "exclude_skippable": True}, pool.assign(skippable=labels.skippable.to_numpy()),
                         labels.drop(columns="skippable"))
    assert from_pool.pid.tolist() == out.pid.tolist()
    msg = raises(BD.SpecError, BD.build, {**spec, "exclude_skippable": True}, pool, labels.drop(columns="skippable"))
    assert "skippable" in msg, msg
    raises(BD.SpecError, BD.validate_spec, {**spec, "exclude_skippable": "yes"})


def test_build_dataset_pool_files():
    import tempfile
    from rlvr.io import load_frame, write_jsonl
    with tempfile.TemporaryDirectory() as d:
        a, b, c = Path(d) / "a.jsonl", Path(d) / "b.jsonl", Path(d) / "c.jsonl"
        write_jsonl(a, pool_frame({6: 3}).to_dict("records"))
        write_jsonl(b, pool_frame({7: 2}, start=10).to_dict("records"))
        write_jsonl(c, pool_frame({8: 2}, start=11).to_dict("records"))  # p11 is also in b
        assert BD.load_pool([a]).equals(load_frame(a))
        assert BD.load_pool([b, a]).pid.tolist() == ["p10", "p11", "p0", "p1", "p2"]
        assert "more than once" in raises(BD.SpecError, BD.load_pool, [a, b, c])


def test_matched_specs_use_relabel():
    from rlvr.config import load_yaml
    for name in ("matched_p_shallow", "matched_p_deep", "matched_p_deeper"):
        spec = load_yaml(ROOT / "configs" / "datasets" / f"{name}.yaml")
        BD.validate_spec(spec)
        assert spec["p_label"] == "relabel" and spec["match_covariates"] == ["str_len"]


def test_relabel_report():
    spec = importlib.util.spec_from_file_location("relabel_report", ROOT / "scripts" / "relabel_report.py")
    RR = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(RR)
    pool, labels = synthetic_pool_and_labels()
    df = pool.merge(labels, on="pid")
    rep = RR.report(df, [{"depth": 2, "group": "L"}, {"depth": 4, "group": "H"}], [0.4, 0.6])
    r, first = rep["d2-L"], df[df.p_hat == 0.5]
    assert r["n_cell"] == 1000 and r["n_relabelled"] == int(df.p_hat_relabel.notna().sum())
    assert r["first_selected"]["n"] == len(first) and r["first_selected"]["mean_p_hat"] == 0.5
    assert abs(r["first_selected"]["mean_p_hat_relabel"] - first.p_hat_relabel.mean()) < 1e-4
    assert r["first_selected"]["frac_relabel_in_range"] == round(float((first.p_hat_relabel == 0.5).mean()), 4)
    assert r["relabel_selected"]["n"] == int((df.p_hat_relabel == 0.5).sum())
    assert sum(r["relabel_selected"]["n_by_len"].values()) == r["relabel_selected"]["n"]
    assert rep["d4-H"]["n_cell"] == 0 and rep["d4-H"]["first_selected"]["mean_p_hat"] is None


def test_calibrate_shards():
    """Multi-GPU labelling: strided shards gathered back give the single-GPU row order."""
    spec = importlib.util.spec_from_file_location("calibrate", ROOT / "scripts" / "calibrate.py")
    CA = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(CA)
    full = pd.DataFrame({"pid": [f"p{i}" for i in range(10)], "p_hat": np.linspace(0, 1, 10)})
    for world in (1, 3, 4, 12):
        idx = [CA.shard(len(full), r, world) for r in range(world)]
        assert sorted(j for i in idx for j in i) == list(range(len(full)))
        parts = [full.iloc[i].assign(_i=i) if i else pd.DataFrame() for i in idx]  # ranks may hold nothing
        assert CA.merge_shards(parts[::-1]).equals(full)


def _calibrate_module():
    spec = importlib.util.spec_from_file_location("calibrate", ROOT / "scripts" / "calibrate.py")
    CA = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(CA)
    return CA


def test_calibrate_label_meta():
    import hashlib
    import json
    import tempfile

    from rlvr.model import env_info
    CA = _calibrate_module()
    cfg = load_config(None, ["label.k=8", "label.temperature=0.7"])
    flags = {"skip_pool": True, "calib_per_cell": 0, "pool_first": 5, "reuse_calib": False}
    with tempfile.TemporaryDirectory() as d:
        ckpt = Path(d) / "runs" / "pt-x-s0" / "ckpt" / "step-30"
        ckpt.mkdir(parents=True)
        blob = bytes(range(256)) * 1000
        (ckpt / "model.safetensors").write_bytes(blob)
        m = CA.label_meta("runs/pt-x-s0/ckpt/step-30", ckpt, cfg, "abc123", 4, env_info("cpu"), flags,
                          ["label.k=8", "label.temperature=0.7"])
        assert m["weights_sha256"] == hashlib.sha256(blob).hexdigest()
        assert m["model_id"] == "pt-x-s0-step-30" and m["ckpt_step"] == 30 and m["ckpt_path"] == str(ckpt)
        assert m["ckpt"] == "runs/pt-x-s0/ckpt/step-30" and m["git_commit"] == "abc123" and m["world"] == 4
        assert m["label"] == cfg["label"] and m["label"]["k"] == 8 and m["label"]["temperature"] == 0.7
        assert m["seed"] == cfg["seed"] and m["overrides"] == ["label.k=8", "label.temperature=0.7"]
        assert set(m["env"]) == {"torch", "gpu", "gpu_mem_gb"} and m["env"]["gpu"] is None
        assert m["transformers"] and m["time"].endswith("Z") and all(m[k] == v for k, v in flags.items())
        json.dumps(m)  # serialisable as written
        (ckpt / "model.safetensors").unlink()
        assert CA.label_meta("x", ckpt, cfg, "abc123", 1, {}, flags, [])["weights_sha256"] is None


def test_calibrate_stops_on_unknown_commit():
    import contextlib
    import io
    import tempfile
    CA = _calibrate_module()
    CA.git_commit = lambda: "unknown"
    with tempfile.TemporaryDirectory() as d:
        missing = str(Path(d) / "no-such-ckpt")
        msg = raises(SystemExit, CA.main, [missing, "--device", "cpu"])  # before the checkpoint is read
        assert "--allow-unknown-commit" in msg, msg
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):  # with the flag it warns and goes on (to the missing checkpoint)
            raises(FileNotFoundError, CA.main, [missing, "--device", "cpu", "--allow-unknown-commit"])
        assert "warning: git commit unknown" in buf.getvalue()
        assert list(Path(d).iterdir()) == []


def test_calibrate_check_outputs():
    """No silent replacement of label files; --reuse-calib only for calib labels made the same way."""
    import json
    import tempfile

    from rlvr import label_meta as LM
    CA = _calibrate_module()
    base = {"model_id": "m", "weights_sha256": "aa", "label": {"k": 32, "temperature": 1.0, "batch_size": 16},
            "max_new_tokens": 128, "eval_version": "v1", "git_commit": "c1", "env": {"torch": "2.14.1", "gpu": "A"},
            "transformers": "5.20.2", "skip_pool": False, "reuse_calib": False, "time": "t1"}
    with tempfile.TemporaryDirectory() as d:
        out, labels = Path(d) / "calib", Path(d) / "labels" / "m.parquet"
        out.mkdir()
        labels.parent.mkdir()
        assert CA.check_outputs(base, out, labels, False) == base  # nothing exists yet
        (out / "calib_labels.parquet").write_bytes(b"x")
        assert "--reuse-calib" in raises(RuntimeError, CA.check_outputs, base, out, labels, False)
        assert CA.check_outputs(base, out, labels, True) == base  # --overwrite
        # reuse: labels without a meta file are reused with a warning and reused_calib None
        reuse = {**base, "reuse_calib": True, "time": "t2"}
        assert CA.check_outputs(reuse, out, labels, False, verbose=False)["reused_calib"] is None
        # reuse: same recipe on another machine / commit is fine, and the first meta is kept
        (out / "label_meta.json").write_text(json.dumps({**base, "skip_pool": True}))
        other = {**reuse, "git_commit": "c2", "env": {"torch": "2.15.0", "gpu": "B"},
                 "label": {**base["label"], "batch_size": 64}}
        got = CA.check_outputs(other, out, labels, False, verbose=False)
        assert got["reused_calib"]["git_commit"] == "c1" and got["git_commit"] == "c2"
        # a run that reuses again keeps the meta of the run that made the labels
        (out / "label_meta.json").write_text(json.dumps(got))
        assert CA.check_outputs({**other, "time": "t3"}, out, labels, False, verbose=False)["reused_calib"]["time"] == "t1"
        # reuse: a different temperature or different weights is refused, also with --overwrite
        for change in ({"label": {**base["label"], "temperature": 0.7}}, {"weights_sha256": "bb"}):
            for ow in (False, True):
                msg = raises(RuntimeError, CA.check_outputs, {**reuse, **change}, out, labels, ow)
                assert "made differently" in msg, msg
        # the pool labels file: refused when it exists, not looked at with --skip-pool
        labels.write_bytes(b"x")
        assert str(labels) in raises(RuntimeError, CA.check_outputs, reuse, out, labels, False)
        assert CA.check_outputs({**reuse, "skip_pool": True}, out, labels, False, verbose=False)["reuse_calib"]

    # comparing two meta files: notes (machine, commit, batch size) against real differences
    d1 = LM.diff(base, {**base, "time": "t9", "git_commit": "c2", "label": {**base["label"], "batch_size": 64},
                        "env": {"torch": "2.15.0", "gpu": "A"}})
    assert set(d1) == {"git_commit", "label.batch_size", "env.torch"} and all(LM.is_note(k) for k in d1)
    d2 = LM.diff(base, {**base, "weights_sha256": "bb", "label": {**base["label"], "k": 64}})
    assert set(d2) == {"weights_sha256", "label.k"} and not any(LM.is_note(k) for k in d2)
    with tempfile.TemporaryDirectory() as d:
        import contextlib
        import io
        a, b, c = (Path(d) / n for n in ("a.json", "b.json", "c.json"))
        a.write_text(json.dumps(base))
        b.write_text(json.dumps({**base, "git_commit": "c2"}))
        c.write_text(json.dumps({**base, "max_new_tokens": 64}))
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            assert LM.main([str(a), str(b)]) == 0 and LM.main([str(a), str(c)]) == 1
        assert "DIFFER max_new_tokens: 128 | 64" in buf.getvalue() and "note   git_commit" in buf.getvalue()


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
