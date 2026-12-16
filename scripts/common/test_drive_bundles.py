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


if __name__ == "__main__":
    unittest.main()
