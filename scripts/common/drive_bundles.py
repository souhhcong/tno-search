"""Copy raw public DECam images to Google Drive as one uncompressed tar per CCD.

    python scripts/common/drive_bundles.py plan      # list bundles, touch nothing
    python scripts/common/drive_bundles.py upload    # bundle, upload, check; resumable
    python scripts/common/drive_bundles.py verify    # compare every bundle with Drive

Local images are only read, never changed or deleted. Candidate folders are
never uploaded. Each bundle's manifest (SHA-256 of every file, MD5 of the tar)
stays in data/common/drive_manifest and is written only after Drive reports the same
MD5, so a manifest means "safely uploaded".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = ROOT / "data/common/drive_manifest"
STAGING = ROOT / "data/drive_staging"
REMOTE = "tnodrive:tno-search"
PRIVATE = ("data/decam_single_season/candidate_a", "data/rubin")  # never uploaded; Rubin data stays local (AGENTS.md)
MIN_FREE = 22_000_000_000
BATCH = 3_000_000_000
NAME = re.compile(r"^c4d_\d{6}_\d{6}(?:_([NS]\d+))?_(?:img|dqm)\.fits$")
LAYOUT = Path(__file__).resolve().parent / "data_layout.json"  # written by refactor.py when data/ folders move


def _layout() -> dict[str, str]:
    """Old data/ folder -> new one ({"data/field_runs": "data/common/field_runs"}); empty before any move."""
    return json.loads(LAYOUT.read_text()) if LAYOUT.is_file() else {}


def _swap(rel: str, pairs: dict[str, str]) -> str:
    for a in sorted(pairs, key=len, reverse=True):
        if rel == a or rel.startswith(a + "/"):
            return pairs[a] + rel[len(a):]
    return rel


def old_path(rel: str) -> str:
    """The path as it was before data/ was regrouped. Drive bundle names keep that layout."""
    return _swap(rel, {v: k for k, v in _layout().items()})


def new_path(rel: str) -> str:
    """Where an old data/ path is now, e.g. a member of a tar uploaded before the regroup."""
    return _swap(rel, _layout())


def bundle_key(rel: str) -> tuple[str, str] | None:
    """Return (folder, ccd) for an uploadable image, or None to keep it local. The folder is in the old layout."""
    if any(rel == p or rel.startswith(p + "/") for p in PRIVATE):
        return None
    folder, _, name = rel.rpartition("/")
    match = NAME.match(name)
    return (old_path(folder), match.group(1) or "all") if match else None


def find_bundles(root: Path = ROOT) -> dict[str, list[str]]:
    """Map 'folder/ccd.tar' (below data/) to its sorted source files."""
    groups = defaultdict(list)
    for path in (root / "data").rglob("c4d_*.fits"):
        rel = path.relative_to(root).as_posix()
        key = bundle_key(rel)
        if key and path.is_file() and not path.is_symlink():
            groups[f"{key[0].removeprefix('data/')}/{key[1]}.tar"].append(rel)
    return {k: sorted(v) for k, v in sorted(groups.items())}


def digest(path: Path, algorithm: str) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def build(root: Path, files: list[str], tar_path: Path) -> dict:
    """Write the tar, then re-read it and check each member against its source."""
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    hashes = {rel: digest(root / rel, "sha256") for rel in files}
    with tarfile.open(tar_path, "w") as tar:
        for rel in files:
            tar.add(root / rel, arcname=rel)
    seen = {}
    with tarfile.open(tar_path) as tar:
        for member in tar:
            seen[member.name] = hashlib.file_digest(tar.extractfile(member), "sha256").hexdigest()
    if seen != hashes:
        raise RuntimeError(f"bundle does not match its source files: {tar_path}")
    return {"bytes": tar_path.stat().st_size, "md5": digest(tar_path, "md5"), "files": hashes}


def remote_md5() -> dict[str, str]:
    """MD5 of every bundle on Drive, as reported by Google."""
    out = subprocess.run(
        ["rclone", "lsjson", REMOTE, "-R", "--files-only", "--hash", "--fast-list"],
        capture_output=True, text=True,
    )
    if out.returncode == 3:  # folder does not exist yet
        return {}
    if out.returncode:
        raise RuntimeError(out.stderr.strip())
    return {x["Path"]: x.get("Hashes", {}).get("md5", "") for x in json.loads(out.stdout)}


def upload() -> None:
    bundles = find_bundles()
    todo = [k for k in bundles if not (MANIFESTS / f"{k}.json").is_file()]
    total = sum((ROOT / f).stat().st_size for k in todo for f in bundles[k])
    print(f"{len(bundles)} bundles, {len(todo)} to upload, {total / 1e9:.1f} GB", flush=True)
    done, start = 0, time.time()
    while todo:
        if shutil.disk_usage(ROOT).free < MIN_FREE + BATCH:
            raise RuntimeError("not enough free disk space to stage the next batch")
        shutil.rmtree(STAGING, ignore_errors=True)
        batch = {}
        while todo and sum(b["bytes"] for b in batch.values()) < BATCH:
            key = todo.pop(0)
            batch[key] = build(ROOT, bundles[key], STAGING / key)
        subprocess.run(
            ["rclone", "copy", str(STAGING), REMOTE, "--transfers", "4", "--checksum",
             "--drive-chunk-size", "64M", "--retries", "5", "--low-level-retries", "20",
             "--stats", "0"],
            check=True,
        )
        have = remote_md5()
        for key, info in batch.items():
            if have.get(key) != info["md5"]:
                raise RuntimeError(f"Drive copy differs from local bundle: {key}")
            out = MANIFESTS / f"{key}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(info, indent=1))
            done += info["bytes"]
        shutil.rmtree(STAGING)
        rate = done / (time.time() - start)
        left = max(total - done, 0) / rate / 3600
        print(f"{done / 1e9:.1f}/{total / 1e9:.1f} GB  {rate / 1e6:.1f} MB/s  {left:.1f} h left  "
              f"last {key}", flush=True)


def verify() -> bool:
    bundles, have = find_bundles(), remote_md5()
    bad = []
    for key, files in bundles.items():
        path = MANIFESTS / f"{key}.json"
        info = json.loads(path.read_text()) if path.is_file() else None
        if info is None or sorted(info["files"]) != files or have.get(key) != info["md5"]:
            bad.append(key)
    print(f"{len(bundles) - len(bad)} of {len(bundles)} bundles match Drive")
    for key in bad:
        print("  problem:", key)
    return not bad


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "upload", "verify"))
    action = parser.parse_args().action
    if action == "plan":
        found = find_bundles()
        size = sum((ROOT / f).stat().st_size for v in found.values() for f in v)
        print(f"{len(found)} bundles, {sum(map(len, found.values()))} files, {size / 1e9:.2f} GB")
        for folder in sorted({k.rpartition('/')[0] for k in found}):
            print("  ", folder)
    elif action == "upload":
        upload()
    else:
        sys.exit(0 if verify() else 1)
