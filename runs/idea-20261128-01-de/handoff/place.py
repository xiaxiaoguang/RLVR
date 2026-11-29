"""Place downloaded files under a new root and render the resume configs (stdlib + PyYAML optional).

    python3 place.py --rlvr-root RLVR_ROOT --hf-dir DATA_ROOT/hf [--relink]

1. Symlinks, mirroring the original layout (bytes stay in DATA_ROOT/hf):
     RLVR_ROOT/<unit> -> HF_DIR/<repo prefix>, see UNITS. Existing correct links are kept, real files or
     directories are never replaced, links pointing elsewhere are replaced only with --relink.
2. Every MANIFEST row must then resolve: RLVR_ROOT/<dest_relpath> exists with the MANIFEST size.
3. Renders runs/idea-20261128-01-de/handoff/rendered/resume-{D,E}.yaml from configs/formal-{D,E}.yaml:
   the original machine's root prefix (read from the config itself) becomes RLVR_ROOT, paths.runs
   becomes runs/idea-20261128-01-de/resume/{arm}; nothing else changes (checked key by key).
Receipt: handoff/rendered/place.json.
"""
import argparse
import csv
import json
import os
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
RUN_REL = "runs/idea-20261128-01-de"
ARMS = {"D": "rl-pt-tree-mix-cf0.0035-s0-matched_p_shallow-G8-s0-de-d",
        "E": "rl-pt-tree-mix-cf0.0035-s0-matched_p_deep-G8-s0-de-e"}
UNITS = [(f"{RUN_REL}/formal/{a}/{n}/ckpt", f"formal/{a}/ckpt") for a, n in ARMS.items()] + \
        [(f"{RUN_REL}/formal/{a}/{n}/rollouts.jsonl", f"formal/{a}/rollouts.jsonl") for a, n in ARMS.items()] + [
    (f"{RUN_REL}/datasets", "datasets"),
    (f"{RUN_REL}/tiny-data", "tiny-data"),
    ("runs/idea-20261121-01-comparison-prep/data-root/eval", "eval-tables/eval"),
    ("runs/idea-20261121-01-comparison-prep/data-root/meta", "eval-tables/meta"),
    ("checkpoints/tree-v1/pt-tree-mix-cf0.0035-s0", "base/pt-tree-mix-cf0.0035-s0"),
    (f"{RUN_REL}/formal-watchdog.jsonl", "records/formal-watchdog.jsonl"),
]
PATH_KEYS = [("rl", "base"), ("paths", "data"), ("paths", "runs"), ("data", "dataset")]


def manifest():
    with open(HERE / "MANIFEST.tsv", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def link(root: Path, hf: Path, relink: bool) -> list:
    done = []
    for dest, repo in UNITS:
        target, path = hf / repo, root / dest
        if not target.exists():
            raise SystemExit(f"missing download {target} (run bootstrap.sh --only download)")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_symlink():
            if os.readlink(path) == str(target):
                done.append([dest, str(target), "kept"])
                continue
            if not relink:
                raise SystemExit(f"{path} links to {os.readlink(path)}, not {target}; pass --relink")
            path.unlink()
        elif path.exists():
            raise SystemExit(f"{path} exists and is not a symlink; refusing to replace it")
        path.symlink_to(target, target_is_directory=target.is_dir())
        done.append([dest, str(target), "created"])
    return done


def old_root(cfg: dict, arm: str) -> str:
    runs = cfg["paths"]["runs"]
    suffix = f"/{RUN_REL}/formal/{arm}"
    if not runs.endswith(suffix):
        raise SystemExit(f"unexpected paths.runs {runs}")
    return runs[: -len(suffix)]


def render(root: Path) -> dict:
    import yaml
    out = {}
    (HERE / "rendered").mkdir(exist_ok=True)
    for arm in ARMS:
        src = root / RUN_REL / "configs" / f"formal-{arm}.yaml"
        text = src.read_text()
        cfg = yaml.safe_load(text)
        old = old_root(cfg, arm)
        new = yaml.safe_load(text.replace(old + "/", str(root) + "/"))
        new["paths"]["runs"] = str(root / RUN_REL / "resume" / arm)
        rendered = yaml.safe_dump(new, sort_keys=False)
        if old in rendered:
            raise SystemExit(f"rendered config still contains {old}")
        changed = {f"{a}.{b}": [cfg[a][b], new[a][b]] for a, b in PATH_KEYS}
        for a, b in PATH_KEYS:
            cfg[a][b] = new[a][b] = None
        if cfg != new:
            raise SystemExit(f"rendering changed more than the path keys of {src}")
        for key, (_, value) in changed.items():
            if key != "paths.runs" and not Path(value).exists():
                raise SystemExit(f"rendered {key} does not exist: {value}")
        path = HERE / "rendered" / f"resume-{arm}.yaml"
        path.write_text(rendered)
        out[arm] = {"config": str(path), "source": str(src), "old_root": old, "changed": changed}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rlvr-root", required=True)
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--relink", action="store_true")
    args = ap.parse_args()
    root, hf = Path(os.path.abspath(args.rlvr_root)), Path(os.path.abspath(args.hf_dir))
    if HERE != root / RUN_REL / "handoff":
        raise SystemExit(f"run place.py from the checkout under --rlvr-root ({root})")
    links = link(root, hf, args.relink)
    rows, bad = manifest(), []
    for r in rows:
        p = root / r["dest_relpath"]
        if not p.is_file() or p.stat().st_size != int(r["size_bytes"]):
            bad.append(r["dest_relpath"])
        elif os.path.realpath(p) != os.path.realpath(hf / r["path_in_repo"]):
            bad.append(f"{r['dest_relpath']} (resolves elsewhere)")
    if bad:
        raise SystemExit(f"{len(bad)} MANIFEST rows do not resolve: {bad[:5]}")
    receipt = {"rlvr_root": str(root), "hf_dir": str(hf), "links": links, "manifest_rows_resolved": len(rows),
               "rendered": render(root)}
    (HERE / "rendered" / "place.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"links": len(links), "manifest_rows_resolved": len(rows),
                      "rendered": [v["config"] for v in receipt["rendered"].values()]}, indent=2))


if __name__ == "__main__":
    main()
