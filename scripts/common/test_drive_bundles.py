import hashlib
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
import drive_bundles as d  # noqa: E402


class Bundles(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        no_layout = mock.patch.object(d, "LAYOUT", self.tmp / "no_layout.json")  # tests use the plain layout
        no_layout.start()
        self.addCleanup(no_layout.stop)

    def test_only_public_images_are_bundled(self):
        names = [
            "data/early/x1/raw/c4d_160930_014119_S12_img.fits",
            "data/early/x1/raw/c4d_160930_014119_S12_dqm.fits",
            "data/early/x1/raw/c4d_160930_014119_N4_img.fits",
            "data/bulge/c4d_190801_230717_img.fits",
            f"{d.PRIVATE[0]}/august/c4d_160930_014119_S12_img.fits",
            "data/early/x1/raw/plan.json",
            "data/early/x1/cutout.fits",
        ]
        for n in names:
            (self.tmp / n).parent.mkdir(parents=True, exist_ok=True)
            (self.tmp / n).write_bytes(n.encode())
        (self.tmp / "data/link").mkdir()
        (self.tmp / "data/link/c4d_160930_014119_S12_img.fits").symlink_to(self.tmp / names[0])
        found = d.find_bundles(self.tmp)
        self.assertEqual({k: len(v) for k, v in found.items()},
                         {"early/x1/raw/S12.tar": 2, "early/x1/raw/N4.tar": 1, "bulge/all.tar": 1})

    def test_bundle_restores_identical_files(self):
        rel = "data/a/c4d_160930_014119_S12_img.fits"
        (self.tmp / "data/a").mkdir(parents=True)
        (self.tmp / rel).write_bytes(b"pixels" * 1000)
        tar = self.tmp / "out/S12.tar"
        info = d.build(self.tmp, [rel], tar)
        with tarfile.open(tar) as t:
            t.extractall(self.tmp / "back", filter="data")
        self.assertEqual((self.tmp / "back" / rel).read_bytes(), (self.tmp / rel).read_bytes())
        self.assertEqual(list(info["files"]), [rel])
        self.assertEqual(info["md5"], d.digest(tar, "md5"))

    def test_drive_names_keep_the_layout_from_before_the_regroup(self):
        layout = self.tmp / "data_layout.json"
        layout.write_text('{"data/runs": "data/common/runs"}')
        with mock.patch.object(d, "LAYOUT", layout):
            self.assertEqual(d.bundle_key("data/common/runs/x3/raw/c4d_160930_014119_S12_img.fits"),
                             ("data/runs/x3/raw", "S12"))
            self.assertEqual(d.new_path("data/runs/x3/raw/a.fits"), "data/common/runs/x3/raw/a.fits")
            self.assertEqual(d.old_path("data/common/runs_2/a"), "data/common/runs_2/a")
            self.assertEqual(d.new_path("data/runs_2/a"), "data/runs_2/a")


    def test_new_files_join_the_bundle_and_old_ones_stay(self):
        old, new = (f"data/a/c4d_{day}_014119_S12_img.fits" for day in ("170930", "150930"))
        (self.tmp / "data/a").mkdir(parents=True)
        for rel in (old, new):
            (self.tmp / rel).write_bytes(rel.encode() * 100)
        tar = self.tmp / "out/S12.tar"
        before = d.build(self.tmp, [old], tar)
        (self.tmp / old).unlink()  # evicted from the Mac: only Drive's bundle has it
        with mock.patch.object(d, "MANIFESTS", self.tmp / "m"):
            (self.tmp / "m/a").mkdir(parents=True)
            (self.tmp / "m/a/S12.tar.json").write_text(json.dumps(before))
            self.assertEqual(d.new_files(d.find_bundles(self.tmp)), {"a/S12.tar": [new]})
        after = d.add_to_bundle(self.tmp, [new], before, tar)
        self.assertEqual(set(after["files"]), {old, new})
        self.assertEqual(after["files"][old], before["files"][old])
        with self.assertRaisesRegex(RuntimeError, "differs from its manifest"):
            d.add_to_bundle(self.tmp, [new], before, tar)


def item(path, id="", folder=True):
    return {"Path": path, "ID": id, "IsDir": folder}


class Destinations(unittest.TestCase):
    """The upload login cannot see Colab's folders, so a plain path would make a second planet_x2."""
    drive = d.by_path([item("planet_x2", "colab"), item("planet_x2/fields", "fields"), item("planet_x2/x.tar", "x", False)])

    def test_uploads_go_into_the_existing_folder_by_id(self):
        self.assertEqual(d.destination("planet_x2/fields/f1/raw", self.drive), "tnodrive,root_folder_id=fields:f1/raw")
        self.assertEqual(d.destination("planet_x2/fields", self.drive), "tnodrive,root_folder_id=fields:")
        self.assertEqual(d.destination("planet_x2_b/raw", self.drive), "tnodrive:tno-search/planet_x2_b/raw")

    def test_two_folders_with_one_name_stop_the_upload(self):
        with self.assertRaisesRegex(RuntimeError, "share the path planet_x2"):
            d.by_path([item("planet_x2", "a"), item("planet_x2", "b")])

    def test_a_file_colab_made_is_never_duplicated(self):
        with mock.patch.object(d, "rclone", return_value="") as rclone:
            with self.assertRaisesRegex(RuntimeError, "cannot replace"):
                d.send(Path("/none"), ["planet_x2/x.tar"], self.drive)
        self.assertEqual([c.args[0] for c in rclone.call_args_list], ["lsf"])

    def test_private_folders_are_not_copied(self):
        for folder in (*d.PRIVATE, "data/rubin/leads", "data", "scripts"):
            with mock.patch.object(d, "rclone", side_effect=AssertionError), self.assertRaisesRegex(RuntimeError, "stays local"):
                d.copy([folder])



class Offload(unittest.TestCase):
    """A stand-in for Drive holds the files as bytes by path."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root, self.drive = Path(tmp.name).resolve(), {}
        self.folder = self.root / "data/sky/raw"
        self.folder.mkdir(parents=True)
        for name in ("a.fits", "b.fits.fz", "notes.json"):
            (self.folder / name).write_bytes(name.encode())

        def send(source, names, drive):
            self.drive |= {n: (source / n).read_bytes() for n in names}

        def rclone(action, source, target):
            Path(target).write_bytes(self.drive[source.removeprefix(d.READ_REMOTE + "/")])

        def on_drive():
            return {n: dict(IsDir=False, Hashes=dict(md5=hashlib.md5(b).hexdigest())) for n, b in self.drive.items()}

        for name, value in dict(ROOT=self.root, MANIFESTS=self.root / "lists", send=send, rclone=rclone, on_drive=on_drive).items():
            patch = mock.patch.object(d, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def here(self):
        return sorted(p.name for p in self.folder.iterdir())

    def test_images_leave_and_come_back(self):
        d.offload(["data/sky/raw"])
        self.assertEqual(self.here(), ["notes.json"])
        d.restore(["data/sky/raw/"])
        self.assertEqual(self.here(), ["a.fits", "b.fits.fz", "notes.json"])
        self.assertEqual((self.folder / "a.fits").read_bytes(), b"a.fits")

    def test_nothing_is_deleted_when_drive_differs(self):
        self.drive["sky/raw/a.fits"] = b"other pixels"
        with self.assertRaises(RuntimeError):
            d.offload(["data/sky/raw"])
        self.assertEqual(self.here(), ["a.fits", "b.fits.fz", "notes.json"])

    def test_a_second_offload_keeps_the_first_list(self):
        d.offload(["data/sky/raw"])
        (self.folder / "c.fits").write_bytes(b"c")
        d.offload(["data/sky/raw"])
        d.restore(["data/sky/raw"])
        self.assertEqual(self.here(), ["a.fits", "b.fits.fz", "c.fits", "notes.json"])

    def test_a_damaged_drive_copy_is_not_restored(self):
        d.offload(["data/sky/raw"])
        self.drive["sky/raw/a.fits"] = b"broken"
        with self.assertRaises(RuntimeError):
            d.restore(["data/sky/raw"])
        self.assertNotIn("a.fits", self.here())

    def test_upload_can_be_limited_to_folders(self):
        bundles = {"a/raw/S1.tar": ["data/a/raw/x"], "ab/raw/S1.tar": ["data/ab/raw/x"]}
        self.assertEqual(list(d.chosen(bundles, ["data/a"])), ["a/raw/S1.tar"])
        self.assertEqual(d.chosen(bundles, []), bundles)


if __name__ == "__main__":
    unittest.main()
