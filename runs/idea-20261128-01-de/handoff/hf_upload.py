"""Resumable upload of the MANIFEST rows to one private Hugging Face model repo (source machine only).

    python hf_upload.py --repo EMLight2/rlvr-idea-20261128-01-de --manifest MANIFEST.tsv [--readme README.hf.md]

Uses the existing login (default token location); never prints a token. Creates the repo as
private if it does not exist; if it exists it must be private and contain only MANIFEST paths
(plus README.md, MANIFEST.tsv, .gitattributes), otherwise it stops. Rows already present remotely
with the same size and sha256 are skipped, so re-running after an interruption resumes.
Sources are opened read-only.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

EXTRA = {"README.md", "MANIFEST.tsv", ".gitattributes"}


def read_manifest(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def remote_files(api, repo):
    out = {}
    for item in api.list_repo_tree(repo, recursive=True, expand=True):
        if getattr(item, "size", None) is None or not hasattr(item, "blob_id"):
            continue  # folders
        lfs = getattr(item, "lfs", None)
        out[item.path] = {"size": item.size, "sha256": lfs.sha256 if lfs else None, "blob_id": item.blob_id}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--readme", default=None)
    ap.add_argument("--batch-bytes", type=int, default=1_400_000_000)
    args = ap.parse_args()
    api = HfApi()
    me = api.whoami()["name"]
    if args.repo.split("/")[0] != me:
        sys.exit(f"repo namespace must be the logged-in account {me}")
    rows = read_manifest(args.manifest)
    allowed = {r["path_in_repo"] for r in rows} | EXTRA
    if api.repo_exists(args.repo, repo_type="model"):
        info = api.model_info(args.repo)
        unexpected = sorted(set(remote_files(api, args.repo)) - allowed)
        if not info.private or unexpected:
            sys.exit(f"existing repo is not ours to fill: private={info.private} unexpected={unexpected[:5]}")
        print(f"repo exists, private={info.private}; resuming", flush=True)
    else:
        api.create_repo(args.repo, repo_type="model", private=True)
        print(f"created private repo {args.repo}", flush=True)
    info = api.model_info(args.repo)
    if not info.private:
        sys.exit("repo is not private; stopping")
    have = remote_files(api, args.repo)
    todo = []
    for r in rows:
        got = have.get(r["path_in_repo"])
        # Small (non-LFS) files have no remote sha256 here; verify_remote.py downloads and hashes them.
        if got and got["size"] == int(r["size_bytes"]) and got["sha256"] in (None, r["sha256"]):
            continue
        src = Path(r["source_path"])
        if src.stat().st_size != int(r["size_bytes"]):
            sys.exit(f"source changed size since MANIFEST: {src}")
        todo.append(r)
    print(f"{len(rows) - len(todo)} rows already remote, {len(todo)} to upload "
          f"({sum(int(r['size_bytes']) for r in todo)} bytes)", flush=True)
    batch, size, n = [], 0, 0
    for i, r in enumerate(todo + [None]):
        if r is not None:
            batch.append(r)
            size += int(r["size_bytes"])
        if batch and (r is None or size >= args.batch_bytes):
            n += 1
            t = time.monotonic()
            ops = [CommitOperationAdd(path_in_repo=b["path_in_repo"], path_or_fileobj=b["source_path"]) for b in batch]
            api.create_commit(args.repo, operations=ops, repo_type="model",
                              commit_message=f"Upload {len(batch)} files (batch {n}, {size} bytes)")
            dt = time.monotonic() - t
            print(f"batch {n}: {len(batch)} files, {size} bytes in {dt:.0f}s ({size / max(dt, 1e-9) / 1e6:.1f} MB/s); "
                  f"first {batch[0]['path_in_repo']}", flush=True)
            batch, size = [], 0
    ops = [CommitOperationAdd(path_in_repo="MANIFEST.tsv", path_or_fileobj=args.manifest)]
    if args.readme:
        ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=args.readme))
    api.create_commit(args.repo, operations=ops, repo_type="model", commit_message="Add MANIFEST.tsv and README")
    print("uploaded MANIFEST.tsv" + (" and README.md" if args.readme else ""), flush=True)


if __name__ == "__main__":
    main()
