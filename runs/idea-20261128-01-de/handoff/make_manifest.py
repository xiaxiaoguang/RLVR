"""Build MANIFEST.tsv for the Hugging Face upload (run on the source machine only).

    python3 runs/idea-20261128-01-de/handoff/make_manifest.py --out runs/idea-20261128-01-de/handoff/MANIFEST.tsv

Columns: path_in_repo, size_bytes, sha256, source_path (source machine, read-only),
dest_relpath (where the file appears under RLVR_ROOT after `bootstrap.sh --only place`;
the bytes themselves live in DATA_ROOT/hf/<path_in_repo> and are reached through symlinks).
Sources are only read. Smoke checkpoints are deliberately excluded.
"""
import argparse
import hashlib
import os
from pathlib import Path

RUN_NAME = "idea-20261128-01-de"
ARM_RUN = {"D": "rl-pt-tree-mix-cf0.0035-s0-matched_p_shallow-G8-s0-de-d",
           "E": "rl-pt-tree-mix-cf0.0035-s0-matched_p_deep-G8-s0-de-e"}
MODEL = "pt-tree-mix-cf0.0035-s0"


def groups(src_root: Path, bulk: Path, eval_root: Path):
    """(repo prefix, source dir or file, dest_relpath prefix)."""
    run = f"runs/{RUN_NAME}"
    out = []
    for arm, name in ARM_RUN.items():
        out.append((f"formal/{arm}/ckpt", bulk / f"formal/{arm}/ckpt", f"{run}/formal/{arm}/{name}/ckpt"))
        out.append((f"formal/{arm}/rollouts.jsonl", bulk / f"formal/{arm}/rollouts.jsonl",
                    f"{run}/formal/{arm}/{name}/rollouts.jsonl"))
    out += [
        ("datasets", bulk / "datasets", f"{run}/datasets"),
        ("tiny-data", bulk / "tiny-data", f"{run}/tiny-data"),
        ("eval-tables/eval", eval_root / "eval", "runs/idea-20261121-01-comparison-prep/data-root/eval"),
        ("eval-tables/meta", eval_root / "meta", "runs/idea-20261121-01-comparison-prep/data-root/meta"),
        (f"base/{MODEL}", src_root / "checkpoints/tree-v1" / MODEL, f"checkpoints/tree-v1/{MODEL}"),
        ("records/formal-watchdog.jsonl", src_root / f"{run}/formal-watchdog.jsonl", f"{run}/formal-watchdog.jsonl"),
    ]
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def walk(src: Path):
    """Files under src, following symlinks (the base weights are a symlink to the data disk)."""
    if src.is_file():
        yield Path(""), src
        return
    for dirpath, dirnames, filenames in os.walk(src, followlinks=True):
        dirnames.sort()
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            yield p.relative_to(src), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", default="/home/lab_admin/workspace/RLVR")
    ap.add_argument("--bulk", default=f"/data/users/lab_admin/migration/RLVR/runs/{RUN_NAME}")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    src_root, bulk = Path(args.src_root), Path(args.bulk)
    eval_root = src_root / "runs/idea-20261121-01-comparison-prep/data-root"
    rows = []
    for prefix, src, dest in groups(src_root, bulk, eval_root):
        if not src.exists():
            raise SystemExit(f"missing source {src}")
        for rel, path in walk(src):
            if path.name.startswith(".") or "__pycache__" in path.parts:
                continue
            repo = f"{prefix}/{rel}" if str(rel) not in ("", ".") else prefix
            dst = f"{dest}/{rel}" if str(rel) not in ("", ".") else dest
            rows.append((repo, path.stat().st_size, sha256(path), os.path.abspath(path), dst))
    rows.sort()
    paths = [r[0] for r in rows]
    if len(paths) != len(set(paths)):
        raise SystemExit("duplicate path_in_repo")
    out = Path(args.out)
    with out.open("w") as f:
        f.write("path_in_repo\tsize_bytes\tsha256\tsource_path\tdest_relpath\n")
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")
    print(f"{out}: {len(rows)} files, {sum(r[1] for r in rows)} bytes")


if __name__ == "__main__":
    main()
