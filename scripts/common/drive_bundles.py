"""Copy raw public DECam images to Google Drive as one uncompressed tar per CCD.

    python scripts/common/drive_bundles.py plan      # list bundles, touch nothing
    python scripts/common/drive_bundles.py upload    # bundle, upload, check; resumable
    python scripts/common/drive_bundles.py verify    # compare every bundle with Drive
    python scripts/common/drive_bundles.py copy data/planet_x2/hsc/corr ...   # other public images, file by file

Local images are only read, never changed or deleted. Candidate folders are
never uploaded. Each bundle's manifest (SHA-256 of every file, MD5 of the tar)
stays in data/common/drive_manifest and is written only after Drive reports the same
MD5, so a manifest means "safely uploaded". New files of a CCD already on Drive are
added to its bundle; the files already in it are kept.

Two logins: tnodrive uploads but sees only files rclone made, not Colab's. Given a path,
it would make a second folder of the same name beside Colab's (this happened to planet_x2
on 22 December 2026). So folders are looked up with the read-only login and used by ID.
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
import tempfile
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = ROOT / "data/common/drive_manifest"
STAGING = ROOT / "data/drive_staging"
REMOTE = "tnodrive:tno-search"
READ_REMOTE = "tnodrive_ro:tno-search"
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


def add_to_bundle(root: Path, new: list[str], old: dict, tar_path: Path) -> dict:
    """Append new files to a bundle fetched from Drive, then re-read it and check every member."""
    if digest(tar_path, "md5") != old["md5"]:
        raise RuntimeError(f"Drive copy differs from its manifest: {tar_path}")
    hashes = old["files"] | {rel: digest(root / rel, "sha256") for rel in new}
    with tarfile.open(tar_path, "a") as tar:
        for rel in new:
            tar.add(root / rel, arcname=rel)
    with tarfile.open(tar_path) as tar:
        seen = {new_path(m.name): hashlib.file_digest(tar.extractfile(m), "sha256").hexdigest() for m in tar}
    if seen != hashes:
        raise RuntimeError(f"bundle does not match its source files: {tar_path}")
    return {"bytes": tar_path.stat().st_size, "md5": digest(tar_path, "md5"), "files": hashes}


def rclone(*args: str) -> str:
    out = subprocess.run(["rclone", *args], capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(out.stderr.strip()[-500:])
    return out.stdout


def by_path(items: list[dict]) -> dict[str, dict]:
    """Drive allows two items with one name; a path then reaches only one of them."""
    found = {}
    for x in items:
        if x["Path"] in found:
            raise RuntimeError(f"two Drive items share the path {x['Path']}; merge them before uploading")
        found[x["Path"]] = x
    return found


def on_drive() -> dict[str, dict]:
    """Every file and folder on Drive, whoever made it."""
    return by_path(json.loads(rclone("lsjson", READ_REMOTE, "-R", "--hash", "--fast-list")))


def md5s(drive: dict[str, dict]) -> dict[str, str]:
    """MD5 of every file, as reported by Google."""
    return {path: x.get("Hashes", {}).get("md5", "") for path, x in drive.items() if not x["IsDir"]}


def destination(folder: str, drive: dict[str, dict]) -> str:
    """Upload path of a folder, starting from the ID of its deepest folder that exists."""
    parts = folder.split("/")
    for n in range(len(parts), 0, -1):
        found = drive.get("/".join(parts[:n]))
        if found and found["IsDir"]:
            return f"{REMOTE.split(':')[0]},root_folder_id={found['ID']}:{'/'.join(parts[n:])}"
    return f"{REMOTE}/{folder}"


def send(source: Path, names: list[str], drive: dict[str, dict]) -> None:
    """Upload files, named by their path below source, into the matching Drive folders."""
    folders = defaultdict(list)
    for name in names:
        folder, _, file = name.rpartition("/")
        folders[folder].append(file)
    for folder, files in sorted(folders.items()):
        to = destination(folder, drive)
        replaced = {f for f in files if f"{folder}/{f}" in drive}
        if replaced and not replaced <= set(rclone("lsf", to, "--files-only").splitlines()):
            raise RuntimeError(f"Colab made files in {folder} that this login cannot replace: {sorted(replaced)[:3]}")
        with tempfile.NamedTemporaryFile("w", suffix=".txt") as chosen:
            chosen.write("\n".join(files))
            chosen.flush()
            rclone("copy", str(source / folder), to, "--files-from-raw", chosen.name, "--transfers", "4",
                   "--checksum", "--drive-chunk-size", "64M", "--retries", "5", "--low-level-retries", "20")


def manifest(key: str) -> dict | None:
    path = MANIFESTS / f"{key}.json"
    return json.loads(path.read_text()) if path.is_file() else None


def new_files(bundles: dict[str, list[str]]) -> dict[str, list[str]]:
    """The files of each bundle that its manifest does not list."""
    new = {k: sorted(set(files) - set((manifest(k) or {"files": ()})["files"])) for k, files in bundles.items()}
    return {k: v for k, v in new.items() if v}


def stage(key: str, new: list[str]) -> dict:
    """Write the bundle to upload below STAGING: a new one, or Drive's with the new files added."""
    old, tar_path = manifest(key), STAGING / key
    if old is None:
        return build(ROOT, new, tar_path)
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    rclone("copyto", f"{READ_REMOTE}/{key}", str(tar_path))
    return add_to_bundle(ROOT, new, old, tar_path)


def upload() -> None:
    new = new_files(find_bundles())
    todo = list(new)
    total = sum((ROOT / f).stat().st_size for files in new.values() for f in files)
    print(f"{len(todo)} bundles to upload, {total / 1e9:.1f} GB of new files", flush=True)
    done, start = 0, time.time()
    while todo:
        if shutil.disk_usage(ROOT).free < MIN_FREE + BATCH:
            raise RuntimeError("not enough free disk space to stage the next batch")
        shutil.rmtree(STAGING, ignore_errors=True)
        batch = {}
        while todo and sum(b["bytes"] for b in batch.values()) < BATCH:
            key = todo.pop(0)
            batch[key] = stage(key, new[key])
        drive = on_drive()
        have = md5s(drive)
        if clash := [k for k in batch if k in have and manifest(k) is None and have[k] != batch[k]["md5"]]:
            raise RuntimeError(f"Drive has a different bundle that no manifest here lists: {clash[:3]}")
        send(STAGING, [k for k in batch if have.get(k) != batch[k]["md5"]], drive)
        have = md5s(on_drive())
        for key, info in batch.items():
            if have.get(key) != info["md5"]:
                raise RuntimeError(f"Drive copy differs from local bundle: {key}")
            out = MANIFESTS / f"{key}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(info, indent=1))
            done += sum((ROOT / f).stat().st_size for f in new[key])
        shutil.rmtree(STAGING)
        rate = done / (time.time() - start)
        print(f"{done / 1e9:.1f}/{total / 1e9:.1f} GB  {rate / 1e6:.1f} MB/s  "
              f"{(total - done) / rate / 3600:.1f} h left  last {key}", flush=True)


def copy(folders: list[str]) -> None:
    """Upload every file directly inside these data/ folders as it is, for public images that are not DECam CCDs."""
    local = {}
    for folder in folders:
        rel = (ROOT / folder).resolve().relative_to(ROOT).as_posix()
        if not rel.startswith("data/") or any(rel == p or rel.startswith(p + "/") or p.startswith(rel + "/") for p in PRIVATE):
            raise RuntimeError(f"stays local: {rel}")
        local |= {p.relative_to(ROOT / "data").as_posix(): digest(p, "md5")
                  for p in sorted((ROOT / rel).iterdir()) if p.is_file() and not p.is_symlink() and p.name != ".DS_Store"}
    drive = on_drive()
    have = md5s(drive)
    if clash := [n for n, md5 in local.items() if n in have and have[n] != md5]:
        raise RuntimeError(f"Drive has different files at {clash[:3]}")
    send(ROOT / "data", [n for n in local if n not in have], drive)
    have = md5s(on_drive())
    if bad := [n for n, md5 in local.items() if have.get(n) != md5]:
        raise RuntimeError(f"Drive copy differs: {bad[:3]}")
    print(f"{len(local)} files match Drive")


def verify() -> bool:
    bundles, have = find_bundles(), md5s(on_drive())
    new = new_files(bundles)
    bad = [k for k in bundles if k in new or have.get(k) != manifest(k)["md5"]]
    print(f"{len(bundles) - len(bad)} of {len(bundles)} bundles match Drive")
    for key in bad:
        print("  problem:", key)
    return not bad


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "upload", "verify", "copy"))
    parser.add_argument("folders", nargs="*", help="for copy: folders below data/")
    args = parser.parse_args()
    action = args.action
    if bool(args.folders) != (action == "copy"):
        parser.error("copy needs folders; the other actions take none")
    if action == "plan":
        found = find_bundles()
        size = sum((ROOT / f).stat().st_size for v in found.values() for f in v)
        print(f"{len(found)} bundles, {sum(map(len, found.values()))} files, {size / 1e9:.2f} GB")
        for folder in sorted({k.rpartition('/')[0] for k in found}):
            print("  ", folder)
    elif action == "upload":
        upload()
    elif action == "copy":
        copy(args.folders)
    else:
        sys.exit(0 if verify() else 1)
