"""Run with: python -B -m unittest scripts/common/test_image_cache.py"""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
import drive_bundles as d
import image_cache as ic

A, B = "data/runs/x1/raw", "data/early/x1/raw"
BUNDLE_A, BUNDLE_B = "runs/x1/raw/S12.tar", "early/x1/raw/S12.tar"  # B was used longest ago


class CacheTest(unittest.TestCase):
    """A small project with two bundles on a pretend Drive, and a disk that starts full."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = redirect_stdout(io.StringIO())
        out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)
        base = Path(tmp.name).resolve()
        self.root, self.remote, self.calls = base / "project", base / "remote", []
        self.layout = base / "data_layout.json"  # absent: data/ has not been regrouped
        p = mock.patch.object(d, "LAYOUT", self.layout)
        p.start()
        self.addCleanup(p.stop)
        for folder in (A, B):
            (self.root / folder).mkdir(parents=True)
            for kind in ("img", "dqm"):
                (self.root / folder / f"c4d_160930_014119_S12_{kind}.fits").write_bytes(f"{folder}{kind}".encode() * 500)
        for key, files in d.find_bundles(self.root).items():
            out = self.root / "data/common/drive_manifest" / f"{key}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(d.build(self.root, files, self.remote / key)))
        self.cache = cache = ic.Cache(self.root, floor=0)
        size, age, real = self.used(), {BUNDLE_A: 5000, BUNDLE_B: 1000}, cache.evictable
        self.star_lists = mock.Mock(side_effect=lambda files: nullcontext())
        for target, name, new in ((ic, "rclone", self.rclone), (ic, "star_lists_for", self.star_lists), (cache, "undeclared", lambda: []),
                                  (cache, "free", lambda: size - self.used()),
                                  (cache, "evictable", lambda: sorted((age[n], s, n) for _, s, n in real()))):
            p = mock.patch.object(target, name, new)
            p.start()
            self.addCleanup(p.stop)

    def used(self):
        return sum(p.stat().st_size for p in (self.root / "data").rglob("*.fits") if not p.is_symlink())

    def rclone(self, command, *args):
        self.calls.append(command)
        if command == "lsjson":
            rows = [dict(Path=p.relative_to(self.remote).as_posix(), Size=p.stat().st_size, Hashes=dict(md5=d.digest(p, "md5")))
                    for p in self.remote.rglob("*.tar")]
            return subprocess.CompletedProcess([], 0, json.dumps(rows), "")
        shutil.copy(self.remote / args[0].removeprefix(ic.READ_REMOTE + "/"), args[1])
        return subprocess.CompletedProcess([], 0, "", "")

    def here(self, folder):
        return sorted((self.root / folder).glob("*.fits"))

    def test_full_disk_deletes_only_the_oldest_bundle(self):
        self.assertEqual(self.cache.make_room(100), [BUNDLE_B])
        self.assertEqual((len(self.here(A)), len(self.here(B))), (2, 0))

    def test_nothing_is_deleted_while_there_is_room(self):
        self.assertEqual(self.cache.make_room(0), [])
        self.assertEqual((len(self.here(A)), len(self.here(B)), self.calls), (2, 2, []))

    def test_dry_run_deletes_nothing(self):
        self.assertEqual(self.cache.make_room(100, dry=True), [BUNDLE_B])
        self.assertEqual(len(self.here(B)), 2)

    def test_a_bundle_whose_copies_differ_is_never_deleted(self):
        tar, image = self.remote / BUNDLE_B, self.here(B)[0]
        for path, harm in ((tar, None), (tar, b"other"), (image, b"x" * image.stat().st_size)):
            with self.subTest(path=path.name, harm=harm):
                good = path.read_bytes()
                path.unlink() if harm is None else path.write_bytes(harm)
                with self.assertRaisesRegex(ic.CacheError, "nothing more was deleted"):
                    self.cache.make_room(6000)
                self.assertEqual(len(self.here(B)), 2)
                path.write_bytes(good)

    def test_drive_failure_deletes_nothing(self):
        with mock.patch.object(ic, "rclone", lambda *a: subprocess.CompletedProcess([], 1, "", "sign-in expired")):
            with self.assertRaisesRegex(ic.CacheError, "sign-in expired"):
                self.cache.make_room(100)
        self.assertEqual(len(self.here(B)), 2)

    def test_images_only_on_this_mac_and_candidates_stay(self):
        mine = self.root / "data/decam_single_season/candidate_a/august/c4d_160930_014119_S12_img.fits"
        new = self.root / A / "c4d_170930_014119_S12_img.fits"
        for p in (mine, new):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"only here")
        with self.assertRaisesRegex(ic.CacheError, "on Drive and not in use"):
            self.cache.make_room(10**9)
        self.assertEqual(len(self.here(B)), 2)  # no pointless deleting when it would not be enough
        self.cache.make_room(sum(p.stat().st_size for p in self.here(B)) + 100)
        self.assertEqual((self.here(A), self.here(B)), ([new], []))
        self.assertTrue(mine.is_file())

    def test_images_in_use_are_kept_and_the_next_oldest_goes(self):
        with self.cache.images(B):
            self.assertEqual(self.cache.make_room(100), [BUNDLE_A])
            self.assertEqual(len(self.here(B)), 2)
        self.assertEqual(self.cache.pins(), [])

    def test_undeclared_program_blocks_deleting(self):
        with mock.patch.object(self.cache, "undeclared", lambda: ["123: search.py"]), self.assertRaisesRegex(ic.CacheError, "123"):
            self.cache.make_room(100)
        self.assertEqual(len(self.here(B)), 2)

    def test_links_to_deleted_images_are_restored(self):
        tile = self.root / "data/tile/raw"
        tile.mkdir(parents=True)
        for p in self.here(B):
            (tile / p.name).symlink_to(p)
        want = {p.name: p.read_bytes() for p in tile.iterdir()}
        self.cache.make_room(100)
        self.assertFalse(any(p.exists() for p in tile.iterdir()))
        self.cache.floor = -10**9
        self.cache.need(["data/tile/raw"])
        self.assertEqual({p.name: p.read_bytes() for p in tile.iterdir()}, want)
        self.assertEqual([*self.root.rglob("*.part"), *(self.root / "data/common/image_cache/staging").rglob("*.tar")], [])

    def test_star_lists_load_beside_the_images(self):
        self.cache.need([B], dry=True)
        self.star_lists.assert_not_called()
        self.cache.need([B])
        self.assertTrue(all(f.startswith(B) for f in self.star_lists.call_args.args[0]))

    def test_a_tar_from_before_the_regroup_restores_to_the_new_folder(self):
        self.cache.make_room(100)
        self.assertEqual(self.here(B), [])
        new = "data/single/early/x1/raw"
        (self.root / new).parent.parent.mkdir(parents=True)
        (self.root / "data/early").rename(self.root / "data/single/early")
        manifest = self.root / "data/common/drive_manifest" / f"{BUNDLE_B}.json"
        manifest.write_text(manifest.read_text().replace(B, new))
        self.layout.write_text(json.dumps({"data/early": "data/single/early"}))
        cache = ic.Cache(self.root, floor=-10**9)
        with mock.patch.object(cache, "undeclared", lambda: []):
            self.assertEqual(cache.bundle_of(f"{new}/c4d_160930_014119_S12_img.fits"), BUNDLE_B)
            cache.need([new])
        self.assertEqual([p.name for p in self.here(new)], ["c4d_160930_014119_S12_dqm.fits", "c4d_160930_014119_S12_img.fits"])
        self.assertFalse((self.root / B).exists())

    def test_a_damaged_drive_copy_is_not_restored(self):
        self.cache.make_room(100)
        (self.remote / BUNDLE_B).write_bytes(b"damaged")
        self.cache.floor = -10**9
        with self.assertRaisesRegex(ic.CacheError, "does not match its manifest"):
            self.cache.need([B])
        self.assertEqual((self.here(B), self.cache.pins()), ([], []))

    def test_archive_is_used_only_when_allowed(self):
        plan = self.root / "data/decam_single_season/overnight/x1/plan"
        plan.mkdir(parents=True)
        (plan / "plan.json").write_text(json.dumps([["c4d_170930_014119", {"md5sum": "a"}, {"md5sum": "b"}, []]]))
        (plan / "c4d_170930_014119_hdr.json").write_text(json.dumps([{}, {"EXTNAME": "S12"}, {"EXTNAME": "S13"}]))
        self.cache.floor = -10**9
        raw = "data/common/field_runs/x1/raw"  # listed in image_cache.ARCHIVE
        image, asked = f"{raw}/c4d_170930_014119_S12_img.fits", []
        with self.assertRaisesRegex(ic.CacheError, "only in the archive"):
            self.cache.need([image])

        def fetch(folder, files, *, total_bytes):
            self.assertEqual(total_bytes, 5_440_000)
            asked.append((folder, sorted(files)))
            for f in files:
                (self.root / f).parent.mkdir(parents=True, exist_ok=True)
                (self.root / f).write_bytes(b"new")

        with mock.patch.object(self.cache, "_from_archive", fetch):
            self.cache.need([raw], ccds={"S12"}, archive=True)
        self.assertEqual(asked, [(raw, sorted([image, image.replace("_img", "_dqm")]))])


class GuardTest(unittest.TestCase):
    def test_drive_is_read_only(self):
        with mock.patch.object(subprocess, "run", side_effect=AssertionError("ran")):
            for bad in (("delete", ic.READ_REMOTE), ("copy", "x", ic.READ_REMOTE), ("sync", "x", ic.READ_REMOTE),
                        ("copyto", "x", ic.READ_REMOTE + "/y"), ("copyto", ic.READ_REMOTE, ic.READ_REMOTE + "/y")):
                with self.assertRaisesRegex(ic.CacheError, "read-only"):
                    ic.rclone(*bad)

    def test_e2_is_sealed(self):
        with self.assertRaisesRegex(ic.CacheError, "sealed"):
            ic.Cache().files(["data/common/field_runs/e2/raw"])

    def test_a_real_undeclared_program_is_seen_until_it_is_declared(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "data").mkdir()
            cache = ic.Cache(Path(tmp))
            # started by a shell that exits, so it is not this test's own child
            out = subprocess.run(["/bin/sh", "-c", f"'{sys.executable}' -c 'import time; time.sleep(60)' >/dev/null 2>&1 & echo $!"],
                                 cwd=tmp, capture_output=True, text=True)
            pid = int(out.stdout)
            seen = lambda: any(line.startswith(f"{pid}:") for line in cache.undeclared())  # noqa: E731
            try:
                end = time.time() + 10
                while not seen() and time.time() < end:
                    time.sleep(0.1)
                self.assertTrue(seen())
                cache.add_pin([], pid)
                self.assertFalse(seen())
            finally:
                os.kill(pid, 9)


if __name__ == "__main__":
    unittest.main()
