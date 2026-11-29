"""Live check that the git branch and the private Hugging Face repo match MANIFEST.tsv (see verify-remote.sh).

    python verify_remote.py --manifest MANIFEST.tsv --repo EMLight2/rlvr-idea-20261128-01-de \
        --git-remote git@github.com:xiaxiaoguang/RLVR.git --branch handoff/idea-20261128-01-de

Exit 0 only if: the branch exists on the remote; the HF repo is private; every MANIFEST row exists
remotely with the same size, and the same sha256 (LFS/xet files: the hub's sha256; small git files:
downloaded and hashed); the remote MANIFEST.tsv is byte-identical to the local one; and the repo holds
nothing besides the MANIFEST rows, MANIFEST.tsv, README.md and .gitattributes. Uses the existing HF
login; never prints a token.
"""
import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

EXTRA = {"MANIFEST.tsv", "README.md", ".gitattributes"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--git-remote", required=True)
    ap.add_argument("--branch", required=True)
    args = ap.parse_args()
    report, ok = {}, True

    p = subprocess.run(["git", "ls-remote", args.git_remote, f"refs/heads/{args.branch}"],
                       capture_output=True, text=True, timeout=120)
    head = p.stdout.split()[0] if p.returncode == 0 and p.stdout.strip() else None
    report["git"] = {"remote": args.git_remote, "branch": args.branch, "head": head}
    ok &= head is not None

    api = HfApi()
    info = api.model_info(args.repo)
    report["hf"] = {"repo": args.repo, "private": info.private, "sha": info.sha}
    ok &= info.private is True
    remote = {}
    for item in api.list_repo_tree(args.repo, revision=info.sha, recursive=True, expand=True):
        if hasattr(item, "blob_id"):
            lfs = getattr(item, "lfs", None)
            remote[item.path] = {"size": item.size, "sha256": lfs.sha256 if lfs else None}
    with open(args.manifest, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    missing, size_bad, sha_bad, small = [], [], [], []
    for r in rows:
        got = remote.get(r["path_in_repo"])
        if got is None:
            missing.append(r["path_in_repo"])
        elif got["size"] != int(r["size_bytes"]):
            size_bad.append(r["path_in_repo"])
        elif got["sha256"] is None:
            small.append(r)
        elif got["sha256"] != r["sha256"]:
            sha_bad.append(r["path_in_repo"])
    with tempfile.TemporaryDirectory(prefix="verify-remote-") as tmp:
        def fetch(path):
            return sha256(hf_hub_download(args.repo, path, local_dir=Path(tmp) / "f", revision=info.sha))
        with cf.ThreadPoolExecutor(8) as pool:
            hashes = dict(zip([r["path_in_repo"] for r in small], pool.map(fetch, [r["path_in_repo"] for r in small])))
            remote_manifest = fetch("MANIFEST.tsv") if "MANIFEST.tsv" in remote else None
    sha_bad += [r["path_in_repo"] for r in small if hashes[r["path_in_repo"]] != r["sha256"]]
    manifest_same = remote_manifest == sha256(args.manifest)
    unexpected = sorted(set(remote) - {r["path_in_repo"] for r in rows} - EXTRA)
    report["files"] = {"manifest_rows": len(rows), "manifest_bytes": sum(int(r["size_bytes"]) for r in rows),
                       "remote_files": len(remote), "verified_by_hub_sha256": len(rows) - len(small) - len(missing) - len(size_bad),
                       "verified_by_download": len(small), "missing": missing, "size_mismatch": size_bad,
                       "sha256_mismatch": sha_bad, "unexpected_remote_files": unexpected,
                       "remote_manifest_identical": manifest_same}
    ok &= not (missing or size_bad or sha_bad or unexpected) and manifest_same
    report["status"] = "passed" if ok else "failed"
    print(json.dumps(report, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
