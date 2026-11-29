"""Frozen paths and small I/O helpers for this experiment. CPU-only imports."""
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys

RUN = Path(__file__).absolute().parent
ROOT = RUN.parents[1]
CODE = RUN / "worktree"
BULK = Path("/data/users/lab_admin/migration/RLVR/runs") / RUN.name
ENV = Path("/work/users/lab_admin/envs/RLVR-rl1080")
HANDOFF = Path("/work/users/lab_admin/shared/IDEA-20261128-01/HANDOFF.md")
HEAD = "9812e43c8e6ae69969b6790948070c08238a1367"
PROVEN = "2f2211953c889583642a4f23dcfd3d8d50418042"
TREE = "2613b7d5f27a17a3fc0a7801e97dc11e6d12626f"
MODEL = "pt-tree-mix-cf0.0035-s0"
BASE = ROOT / "checkpoints/tree-v1" / MODEL
TASK_CONFIG = CODE / "configs/tasks/tree_v1.yaml"
OLD = ROOT / "data/tree-v1/rl_pool" / MODEL / "pilot_candidates.jsonl"
EXT = ROOT / "runs/tree-v1-ext" / MODEL / "calib/pilot_candidates.jsonl"
LABELS = ROOT / "data/tree-v1-merged/labels"
PRIOR = ROOT / "runs/idea-20261121-01-paired-rl"
EVAL_ROOT = ROOT / "runs/idea-20261121-01-comparison-prep/data-root"
REFERENCE_CONFIG = CODE / "experiments/paired-rl/configs" / f"main-{MODEL}.yaml"
REFERENCE_SUMMARY = PRIOR / "main/output" / f"rl-{MODEL}-pilot_candidates-G8-s0-paired-original/summary.json"
EVAL_COUNTS = {"E1": 1200, "E2": 1800, "E3": 900, "E4": 800, "probe": 575}
ARMS = {"D": ("matched_p_shallow", 2, "L"), "E": ("matched_p_deep", 4, "H")}
FORMAL_STEPS = 500
B, G = 64, 8
SMOKE_STEPS = 2
CAP, SMOKE_CAP = 270_000, 900
SHUTDOWN = 30
FROZEN_DIFFS = {"data.dataset", "paths.runs", "rl.tag"}

PINNED = {
    LABELS / f"{MODEL}.parquet": "7424e8e908b7add23612975d9e525847e8dbd5671a9ab0b2d179d73f5558cc95",
    BASE / "model.safetensors": "6476c96d6a50ce809791379f64cd1d93332ba031d7c1f5a29077b84201c13ee8",
    ENV / "uv.lock": "da9cbed8ab7ca6484c55505bdb4b4d7700efcc328330f823246870bc87f292b9",
}


def need(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def file_id(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return {"bytes": Path(path).stat().st_size, "sha256": digest.hexdigest()}


def read_json(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    with Path(path).open() as f:
        for line in f:
            yield json.loads(line)


def write_json(path, obj, *, replace=False):
    if not replace:
        with path.open("x") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
        return
    tmp = path.with_suffix(path.suffix + ".writing")
    with tmp.open("w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    sync_dir(path.parent)


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def append_json(path, obj):
    with path.open("a") as f:
        f.write(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")


def write_jsonl(path, rows):
    with path.open("x") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def git(*args, root=CODE):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def spec_path(arm):
    return CODE / "configs/datasets/de-cf0.0035" / f"{ARMS[arm][0]}.yaml"


def dataset_path(arm, output=RUN):
    return output / "datasets" / f"{ARMS[arm][0]}.jsonl"


def config_path(mode, arm, output=RUN, resolved=False):
    name = f"{mode}-{arm}" + (".resolved" if resolved else "") + ".yaml"
    return output / "configs" / name


def order_path(arm, output=RUN):
    return output / "order" / f"expected-{arm}.jsonl"


def python_source():
    paths = git("ls-files", "rlvr/*.py", "scripts/grpo.py", "scripts/build_dataset.py").splitlines()
    return [CODE / p for p in paths]


def trainer():
    need(os.environ.get("PYTHONPATH") == str(CODE), "use env.sh to select the isolated worktree")
    return import_module("scripts.grpo")


def imports_receipt():
    permitted = set(python_source())
    modules = {}
    for name, module in sorted(sys.modules.items()):
        if name == "rlvr" or name.startswith("rlvr.") or name in ("scripts.grpo", "scripts.build_dataset"):
            path = Path(module.__file__).absolute()
            need(path.resolve() in permitted, f"unexpected imported source: {name} {path}")
            modules[name] = {"path": str(path), **file_id(path)}
    return {"head": HEAD, "tree": TREE, "cwd": os.getcwd(), "python": sys.executable, "modules": modules}


def validate_identities():
    need(git("rev-parse", "HEAD") == HEAD and git("rev-parse", "HEAD^{tree}") == TREE, "worktree version changed")
    need(git("status", "--porcelain", "--untracked-files=no") == "", "tracked worktree content changed")
    inputs = read_json(RUN / "inputs.json")
    need((inputs["head"], inputs["tree"]) == (HEAD, TREE), "input manifest code mismatch")
    for manifest in (inputs["files"], read_json(RUN / "runner.json")):
        for path, expected in manifest.items():
            need(file_id(path) == expected, f"file identity changed: {path}")
    for path, sha in PINNED.items():
        need(inputs["files"][str(path)]["sha256"] == sha, f"pinned SHA256 mismatch: {path}")
    return inputs
