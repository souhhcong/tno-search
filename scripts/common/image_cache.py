"""This Mac's disk as a cache over two read-only stores: Google Drive, then the public archive.

    python scripts/common/image_cache.py status                  # what is here, what is on Drive, who is using what
    python scripts/common/image_cache.py need PATH...            # put images back, from Drive first
    python scripts/common/image_cache.py need PATH... --archive  # also download what Drive does not have
    python scripts/common/image_cache.py free 30                 # make sure 30 GB are free
    python scripts/common/image_cache.py pin PATH... --pid N     # keep these here while program N runs
    python scripts/common/image_cache.py check                   # compare every Drive copy with its manifest

PATH is an image, a folder of images, or a folder of links to images such as a tile's raw/.
--dry-run shows what need or free would do. --ccd S4,N3 keeps need to some CCDs.

In a script, around any code that reads images:

    from image_cache import images
    with images("data/decam_single_season/overnight/x1/field/tiles/t+02+01/raw"):
        ...

When the disk is full, the images unused for longest are deleted, one bundle (one CCD of one
folder) at a time, and only as many as needed. Before a bundle goes, its Drive copy must match the
manifest now, and every local file must match it byte for byte. Images that are only on this Mac,
data/decam_single_season/candidate_a, and anything in use are never deleted. Nothing is ever written to Drive here;
adding new images to it stays a separate step, scripts/common/drive_bundles.py upload.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from drive_bundles import NAME, PRIVATE, bundle_key, digest, new_path

ROOT = Path(__file__).resolve().parents[2]
FLOOR = 24_000_000_000  # stay above the 20 GB rule and the 22-24 GB checks in the search code
READ_ONLY = ("lsjson", "copyto")  # the only rclone commands used, always with Drive as the source
# Reads go through a drive.readonly login: it also sees the bundles Colab wrote, which drive_bundles.REMOTE's
# drive.file login (used for uploads in drive_bundles.py) cannot.
READ_REMOTE = "tnodrive_ro:tno-search"
# Bundles fetched at once. On 16 December one bundle came at 22 MB/s; 4 at once reached the 40-45 MB/s
# ceiling of this Mac and Drive, and 8 or 16 were no faster (docs/data.md).
PARALLEL = 4

# Folders that can be refilled from the archive: exposure list, folder with the headers.
ARCHIVE = {
    "data/decam_single_season/cross_season/raw": ("data/decam_single_season/cross_season/inventory.json", "data/decam_single_season/cross_season/raw"),
    **{f"data/common/field_runs/{f}/raw": (f"data/decam_single_season/overnight/{f}/plan/plan.json", f"data/decam_single_season/overnight/{f}/plan")
       for f in ("s1", "s2", "x1", "x2", "x3", "c1", "c2", "c3")},
    **{f"data/decam_single_season/overnight/seasons/{f}/raw": (f"data/decam_single_season/overnight/seasons/{f}/chosen.json", f"data/decam_single_season/overnight/seasons/{f}/raw")
       for f in ("s2", "x1", "x2", "x3", "c1", "c2", "c3")},
}


class CacheError(RuntimeError):
    """The cache could not do what was asked. Nothing is silently skipped."""


def rclone(command: str, *args: str) -> subprocess.CompletedProcess:
    """Run one read-only rclone command. The destination may never be Drive."""
    remote = READ_REMOTE.split(":")[0] + ":"
    if command not in READ_ONLY or (command == "copyto" and (not args[0].startswith(remote) or args[1].startswith(remote))):
        raise CacheError(f"refused: Drive is read-only here ({command})")
    return subprocess.run(["rclone", command, *args], capture_output=True, text=True)


class Cache:
    def __init__(self, root: Path = ROOT, floor: int = FLOOR):
        self.root, self.floor = Path(root).resolve(), floor
        self.manifests = self.root / "data/common/drive_manifest"
        self.home = self.root / "data/common/image_cache"
        self._bundles: dict[str, dict] | None = None

    # what exists -------------------------------------------------------------------------------

    @property
    def bundles(self) -> dict[str, dict]:
        """Every bundle that was verified on Drive: size, MD5 of the tar, SHA-256 of each file."""
        if self._bundles is None:
            self._bundles = {p.relative_to(self.manifests).as_posix()[:-5]: json.loads(p.read_text())
                             for p in sorted(self.manifests.rglob("*.tar.json"))}
        return self._bundles

    def bundle_of(self, rel: str) -> str | None:
        key = bundle_key(rel)
        name = f"{key[0].removeprefix('data/')}/{key[1]}.tar" if key else None
        return name if name in self.bundles and rel in self.bundles[name]["files"] else None

    def drive(self) -> dict[str, tuple[int, str]]:
        """Size and MD5 of every bundle, as Google reports them now."""
        out = rclone("lsjson", READ_REMOTE, "-R", "--files-only", "--hash", "--fast-list")
        if out.returncode:
            raise CacheError(f"cannot list Drive: {out.stderr.strip()[-300:]}")
        return {x["Path"]: (x["Size"], x.get("Hashes", {}).get("md5", "")) for x in json.loads(out.stdout)}

    def free(self) -> int:
        return shutil.disk_usage(self.root).free

    def local(self, name: str) -> list[Path]:
        return [p for p in (self.root / f for f in self.bundles[name]["files"]) if p.is_file() and not p.is_symlink()]

    # who is using what -------------------------------------------------------------------------

    @contextlib.contextmanager
    def lock(self):
        """One program at a time may delete, restore or pin."""
        self.home.mkdir(parents=True, exist_ok=True)
        with (self.home / "lock").open("w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield

    @staticmethod
    def processes() -> dict[int, tuple[int, str, str]]:
        """pid -> parent, start time, command."""
        out = subprocess.run(["ps", "-Ao", "pid=,ppid=,lstart=,command="], capture_output=True, text=True, check=True,
                             env={**os.environ, "LC_ALL": "C"}).stdout
        rows = (line.split(None, 7) for line in out.splitlines())
        return {int(r[0]): (int(r[1]), " ".join(r[2:7]), r[7] if len(r) > 7 else "") for r in rows}

    def pins(self) -> list[dict]:
        """Declarations of programs that are still running. Old ones are removed."""
        live, out = self.processes(), []
        for path in sorted((self.home / "pins").glob("*.json")):
            pin = json.loads(path.read_text())
            if pin["pid"] in live and live[pin["pid"]][1] == pin["started"]:
                out.append(pin)
            else:
                path.unlink(missing_ok=True)
        return out

    def add_pin(self, paths: list[str], pid: int | None = None) -> Path:
        pid = os.getpid() if pid is None else pid
        live = self.processes()
        if pid not in live:
            raise CacheError(f"no running program has id {pid}")
        names = sorted({b for b in map(self.bundle_of, self.files(paths, known=True)) if b}) if paths else []
        path = self.home / "pins" / f"{pid}_{time.time_ns()}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(pid=pid, started=live[pid][1], command=live[pid][2][:200], bundles=names)))
        return path

    def undeclared(self) -> list[str]:
        """Python programs working in this project that did not say which images they use."""
        live, pinned = self.processes(), {p["pid"] for p in self.pins()}
        family = set()  # this program and the shells it was started from
        pid = os.getpid()
        while pid in live and pid not in family:
            family.add(pid)
            pid = live[pid][0]
        out = subprocess.run(["lsof", "-a", "-d", "cwd", "-c", "/python/i", "-Fpn"], capture_output=True, text=True).stdout
        found, pid = [], 0
        for line in out.splitlines():
            if line.startswith("p"):
                pid = int(line[1:])
            elif line.startswith("n") and pid in live and (line[1:] == str(self.root) or line[1:].startswith(f"{self.root}/")):
                chain, up = [], pid
                while up in live and up not in chain:
                    chain.append(up)
                    up = live[up][0]
                if pid not in family and os.getpid() not in chain and not pinned & set(chain):
                    found.append(f"{pid}: {live[pid][2][:110]}")
        return found

    # finding images ----------------------------------------------------------------------------

    def target(self, link: Path) -> str | None:
        """Image a link points to, also when that image has been deleted. None if it is outside the project."""
        path = Path(os.path.normpath(link.parent / os.readlink(link)))
        return path.relative_to(self.root).as_posix() if path.is_relative_to(self.root) else None

    def files(self, paths: list[str], ccds: set[str] | None = None, known: bool = False) -> list[str]:
        """Project-relative image files meant by the given files, folders or folders of links.

        known=True leaves out exposures that only the archive lists.
        """
        out = set()
        for path in paths:
            p = Path(path)
            p = p if p.is_absolute() else self.root / p
            rel = Path(os.path.normpath(p)).relative_to(self.root).as_posix()
            if any(part.lower() == "e2" or part.lower().startswith("e2_") for part in Path(rel).parts):
                raise CacheError("field E2 is sealed")
            before = len(out)
            if (p.match("ps1_*.fits") and not p.is_symlink()
                    and rel.startswith("data/rubin/rubin_known/history/progressive/ps1/")):
                # Local pilot cutouts are required explicitly and have no Drive bundle.
                if ccds:
                    raise CacheError("DECam CCD selection cannot be applied to PS1")
                out.add(rel)
            elif NAME.match(p.name):
                out.add(self.target(p) if p.is_symlink() else rel)
            else:
                for link in p.glob("c4d_*.fits"):
                    if link.is_symlink():
                        out.add(self.target(link))
                    elif NAME.match(link.name):
                        out.add(link.relative_to(self.root).as_posix())
                for name, info in self.bundles.items():
                    if new_path(f"data/{name}").startswith(f"{rel}/"):
                        out.update(info["files"])
                if not known and rel in ARCHIVE:
                    out.update(f"{rel}/{key}_{ext}_{kind}.fits" for key, _, _, want in self.archive_plan(rel) for _, ext in want
                               for kind in ("img", "dqm"))
            if len(out) == before and not known:
                raise CacheError(f"no images known for {path}")
        out.discard(None)
        return sorted(f for f in out if not ccds or NAME.match(Path(f).name)[1] in ccds)

    def archive_plan(self, folder: str) -> list:
        """Exposures of one folder with every CCD: [key, image, mask, [[hdu, ccd], ...]]."""
        listing, headers = (self.root / x for x in ARCHIVE[folder])
        if not listing.is_file():
            return []
        rows = []
        for key, im, mk, _ in json.loads(listing.read_text()):
            h = headers / f"{key}_hdr.json"
            if h.is_file():
                rows.append([key, im, mk, [[i, x["EXTNAME"]] for i, x in enumerate(json.loads(h.read_text())[1:], 1) if x.get("EXTNAME")]])
        return rows

    # deleting ----------------------------------------------------------------------------------

    def evictable(self) -> list[tuple[float, int, str]]:
        """(last use, bytes, bundle) of everything here that is on Drive and not in use, oldest first."""
        used = {b for p in self.pins() for b in p["bundles"]}
        out = []
        for name, info in self.bundles.items():
            if name in used or any(f == p or f.startswith(p + "/") for p in PRIVATE for f in info["files"]):
                continue
            stats = [p.stat() for p in self.local(name)]
            if stats:
                out.append((max(max(s.st_atime, s.st_mtime, s.st_ctime) for s in stats), sum(s.st_size for s in stats), name))
        return sorted(out)

    def _make_room(self, extra: int, dry: bool) -> list[str]:
        short = self.floor + extra - self.free()
        if short <= 0:
            return []
        chosen, total = [], 0
        for last, size, name in self.evictable():
            if total >= short:
                break
            chosen.append((name, size))
            total += size
        if total < short:
            raise CacheError(f"need {short / 1e9:.1f} GB more space, but only {total / 1e9:.1f} GB here is on Drive and not in use")
        if dry:
            print(f"would delete {len(chosen)} bundles, {total / 1e9:.1f} GB")
            return [name for name, _ in chosen]
        busy = self.undeclared()
        if busy:
            raise CacheError("will not delete while these programs run without saying which images they use:\n  " + "\n  ".join(busy)
                             + "\nuse: image_cache.py pin PATH... --pid N  (no PATH if it uses none)")
        before, remote, gone = self.free(), self.drive(), []
        for name, size in chosen:
            info, here = self.bundles[name], self.local(name)
            if remote.get(name) != (info["bytes"], info["md5"]):
                raise CacheError(f"the Drive copy of {name} is missing or changed, so nothing more was deleted")
            wrong = [p.name for p in here if digest(p, "sha256") != info["files"][p.relative_to(self.root).as_posix()]]
            if wrong:
                raise CacheError(f"{name}: {wrong[0]} on this Mac differs from Drive, so nothing more was deleted")
            for p in here:
                p.unlink()
            gone.append(name)
            self.log(action="delete", bundle=name, files=len(here), bytes=size)
        print(f"deleted {len(gone)} bundles that are safe on Drive, {total / 1e9:.1f} GB", flush=True)
        if self.free() < self.floor + extra:
            raise CacheError(f"deleted {total / 1e9:.1f} GB but free space only rose by {(self.free() - before) / 1e9:.1f} GB; "
                             "a snapshot or another program may be holding it")
        return gone

    def make_room(self, extra: int = 0, dry: bool = False) -> list[str]:
        """Delete the least recently used images that are safe on Drive until floor + extra bytes are free."""
        with self.lock():
            return self._make_room(extra, dry)

    # restoring ---------------------------------------------------------------------------------

    def _from_drive(self, name: str) -> int:
        info = self.bundles[name]
        missing = {f for f in info["files"] if not (self.root / f).exists()}
        tar = self.home / "staging" / name
        tar.parent.mkdir(parents=True, exist_ok=True)
        try:
            out = rclone("copyto", f"{READ_REMOTE}/{name}", str(tar), "--retries", "5", "--low-level-retries", "20")
            if out.returncode:
                raise CacheError(f"cannot read {name} from Drive: {out.stderr.strip()[-300:]}")
            if digest(tar, "md5") != info["md5"]:
                raise CacheError(f"{name} from Drive does not match its manifest")
            with tarfile.open(tar) as t:
                for member in t:
                    rel = new_path(member.name)  # tars made before data/ was regrouped hold the old paths
                    if rel not in missing or not member.isfile():
                        continue
                    target = self.root / rel
                    part = target.with_name(target.name + ".part")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        with part.open("wb") as f:
                            shutil.copyfileobj(t.extractfile(member), f)
                        if digest(part, "sha256") != info["files"][rel]:
                            raise CacheError(f"{rel} from Drive does not match its manifest")
                        part.replace(target)
                    finally:
                        part.unlink(missing_ok=True)
                    missing.discard(rel)
        finally:
            tar.unlink(missing_ok=True)
        if missing:
            raise CacheError(f"{name} on Drive lacks {sorted(missing)[0]}")
        self.log(action="restore", bundle=name, bytes=info["bytes"])
        return info["bytes"]

    def _from_archive(self, folder: str, files: set[str], *, total_bytes=0) -> None:
        import cross_archive as ca

        plan = [[k, im, mk, [w for w in want if any(f"{folder}/{k}_{w[1]}_{s}.fits" in files for s in ("img", "dqm"))]]
                for k, im, mk, want in self.archive_plan(folder)]
        old, ca.RAW, ca.ROOT = (ca.RAW, ca.ROOT), self.root / folder, self.home
        try:
            ca.RAW.mkdir(parents=True, exist_ok=True)
            ca.fetch([r for r in plan if r[3]], total_bytes=total_bytes)
        finally:
            ca.RAW, ca.ROOT = old
        self.log(action="archive", folder=folder, files=len(files))

    def need(self, paths: list[str], ccds: set[str] | None = None, archive: bool = False, dry: bool = False, pin: bool = False) -> Path | None:
        """Make sure these images are on disk: from Drive first, then from the archive if allowed."""
        files = self.files(paths, ccds, known=not archive)
        with self.lock():
            mark = self.add_pin(paths) if pin or not dry else None  # so making room never deletes what was asked for
            try:
                missing = [f for f in files if not (self.root / f).exists()]
                names = sorted({b for b in map(self.bundle_of, missing) if b})
                rest = {f for f in missing if not self.bundle_of(f)}
                size = sum(self.bundles[n]["bytes"] for n in names)
                far = sum(5_300_000 if f.endswith("_img.fits") else 140_000 for f in rest)
                print(f"{len(files)} images: {len(files) - len(missing)} here, {len(missing) - len(rest)} on Drive ({size / 1e9:.1f} GB), "
                      f"{len(rest)} only in the archive (about {far / 1e9:.1f} GB)", flush=True)
                if not archive:
                    more = len(set(self.files(paths, ccds)) - set(files))
                    if more:
                        print(f"not fetched: {more} more images of these folders exist only in the archive (--archive)", flush=True)
                unknown = sorted(f for f in rest if f.rpartition("/")[0] not in ARCHIVE)
                if unknown:
                    raise CacheError(f"{len(unknown)} images are neither here nor on Drive and have no archive list, first {unknown[0]}")
                if rest and not archive:
                    raise CacheError(f"{len(rest)} images are only in the archive, first {min(rest)}; add --archive to download them")
                if missing:
                    staging = sorted((self.bundles[n]["bytes"] for n in names), reverse=True)[:PARALLEL]
                    self._make_room(size + far + sum(staging), dry)
                if not dry:
                    with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
                        jobs = [pool.submit(self._from_drive, name) for name in names]
                        try:
                            for i, (name, job) in enumerate(zip(names, jobs), 1):
                                job.result()
                                print(f"{i}/{len(names)} {name}", flush=True)
                        except BaseException:
                            for job in jobs:
                                job.cancel()
                            raise
                    for folder in sorted({f.rpartition("/")[0] for f in rest}):
                        self._from_archive(folder, {f for f in rest if f.startswith(folder + "/")}, total_bytes=far)
                    lost = [f for f in files if not (self.root / f).exists()]
                    if lost:
                        raise CacheError(f"{len(lost)} images could not be fetched, first {lost[0]}")
            except BaseException:
                if mark:
                    mark.unlink(missing_ok=True)
                raise
            if mark and not pin:
                mark.unlink(missing_ok=True)
                mark = None
        return mark

    @contextlib.contextmanager
    def images(self, *paths: str, archive: bool = False):
        """Bring these images here and keep them until the block ends."""
        mark = self.need(list(map(str, paths)), archive=archive, pin=True)
        try:
            yield
        finally:
            mark.unlink(missing_ok=True)

    # reporting ---------------------------------------------------------------------------------

    _log_lock = threading.Lock()

    def log(self, **event) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        with self._log_lock, (self.home / "events.jsonl").open("a") as f:
            f.write(json.dumps(dict(t=round(time.time(), 2), **event)) + "\n")

    def status(self) -> None:
        rows: dict[str, list[float]] = {}
        for name, info in self.bundles.items():
            here = self.local(name)
            r = rows.setdefault(name.rpartition("/")[0], [0, 0, 0.0, 0.0])
            r[0] += len(here)
            r[1] += len(info["files"])
            r[2] += sum(p.stat().st_size for p in here) / 1e9
            r[3] += info["bytes"] / 1e9
        print(f"{'folder under data/':32s}{'here':>7s}{'Drive':>8s}{'GB here':>9s}{'GB Drive':>10s}")
        for folder, r in sorted(rows.items(), key=lambda x: -x[1][3]):
            print(f"{folder:32s}{r[0]:7d}{r[1]:8d}{r[2]:9.1f}{r[3]:10.1f}")
        only = [p for p in (self.root / "data").rglob("c4d_*.fits") if not p.is_symlink() and not self.bundle_of(p.relative_to(self.root).as_posix())]
        free = self.free()
        print(f"\nonly on this Mac, never deleted: {len(only)} images, {sum(p.stat().st_size for p in only) / 1e9:.1f} GB")
        print(f"free: {free / 1e9:.1f} GB; images are deleted when it would drop below {self.floor / 1e9:.0f} GB")
        print(f"can be deleted if needed: {sum(e[1] for e in self.evictable()) / 1e9:.1f} GB")
        for p in self.pins():
            print(f"in use by {p['pid']}: {len(p['bundles'])} bundles  {p['command'][:80]}")
        for line in self.undeclared():
            print(f"running without a declaration, blocks deleting: {line}")

    def check(self) -> bool:
        remote = self.drive()
        bad = [n for n, i in self.bundles.items() if remote.get(n) != (i["bytes"], i["md5"])]
        print(f"{len(self.bundles) - len(bad)} of {len(self.bundles)} bundles on Drive match their manifest")
        for name in bad:
            print("  problem:", name)
        return not bad


def images(*paths: str, archive: bool = False):
    """Context manager for scripts: fetch these images if needed and keep them until the block ends."""
    return Cache().images(*paths, archive=archive)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("status", "need", "free", "pin", "check"))
    ap.add_argument("what", nargs="*", help="paths, or gigabytes for free")
    ap.add_argument("--archive", action="store_true", help="allow downloads from the public archive")
    ap.add_argument("--ccd", help="only these CCDs, such as S4,N3")
    ap.add_argument("--pid", type=int, help="program that uses the images")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cache = Cache()
    try:
        if a.action == "status":
            cache.status()
        elif a.action == "check":
            sys.exit(0 if cache.check() else 1)
        elif a.action == "need":
            cache.need(a.what, set(a.ccd.split(",")) if a.ccd else None, a.archive, a.dry_run)
        elif a.action == "free":
            want = int(float(a.what[0]) * 1e9) if a.what else cache.floor
            if not cache.make_room(max(0, want - cache.floor), a.dry_run):
                print(f"nothing to delete: {cache.free() / 1e9:.1f} GB free")
        elif a.pid is None:
            ap.error("pin needs --pid")
        else:
            with cache.lock():
                print(f"kept while {a.pid} runs: {len(json.loads(cache.add_pin(a.what, a.pid).read_text())['bundles'])} bundles")
    except CacheError as ex:
        sys.exit(f"image cache: {ex}")


if __name__ == "__main__":
    main()
