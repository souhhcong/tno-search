"""Tests for refactor.py: moving data/ folders."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refactor  # noqa: E402


class DataMove(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        r = self.root
        img = r / "data/field_runs/e1/raw/c4d_1_N4_img.fits"
        img.parent.mkdir(parents=True)
        img.write_bytes(b"pixels")
        a = r / "data/overnight/x/raw/c4d_1_N4_img.fits"           # absolute link into another moved folder
        a.parent.mkdir(parents=True)
        os.symlink(img, a)
        b = r / "data/validation_s1/raw/c4d_1_N4_img.fits"         # relative link across moved folders
        b.parent.mkdir(parents=True)
        os.symlink("../../field_runs/e1/raw/c4d_1_N4_img.fits", b)
        c = r / "data/field_runs/e1/tiles/t/raw/c4d_1_N4_img.fits"  # relative link inside one folder
        c.parent.mkdir(parents=True)
        os.symlink("../../../raw/c4d_1_N4_img.fits", c)
        self.report = r / "data/bench/run/report.json"
        self.report.parent.mkdir(parents=True)
        self.report_before = json.dumps({"raw": "data/field_runs/e1/raw", "abs": f"{r}/data/overnight/x",
                                         "other": "metadata/field_runs", "url": "https://x.org/data/bench/1"}).encode()
        self.report.write_bytes(self.report_before)
        self.frozen = r / "data/bench/run/code/s2_common.py"
        self.frozen.parent.mkdir(parents=True)
        self.frozen.write_text('RAW = "data/field_runs/e1/raw"\n')
        self.log = r / "data/bench/run/run.log"
        self.log.write_text("read data/field_runs/e1/raw\n")
        self.sh = r / "data/bench/run/again.sh"
        self.sh.write_text(".venv/bin/python scripts/bench/tile5.py --raw data/field_runs/e1/raw\n")
        (r / "scripts").mkdir()
        (r / ".refactor").mkdir()
        (r / ".refactor/moved.json").write_text(json.dumps({"scripts/bench/tile5.py": {
            "to": "scripts/decam_multi_season/tile5.py"}}))
        self.code = r / "scripts/x.py"
        self.code.write_text('A = "data/bench/run"\nB = ROOT / "data" / "bench" / "run"\nC = "data/benchmark"\n')
        self.map = {"field_runs": "common/field_runs", "overnight": "single/overnight",
                    "validation_s1": "single/validation_s1", "bench": "multi/bench"}

    def tearDown(self):
        self.tmp.cleanup()

    def test_dry_run_changes_nothing(self):
        stats = refactor.data_move(self.map, apply=False, root=self.root, code_roots=("scripts",))
        self.assertTrue((self.root / "data/field_runs").is_dir())
        self.assertEqual(self.report.read_bytes(), self.report_before)
        self.assertEqual(stats["links"], 2)          # the in-folder relative link needs no change
        self.assertEqual(stats["data_files"], 3)     # report.json, again.sh and the code copy

    def test_move(self):
        refactor.data_move(self.map, apply=True, root=self.root, code_roots=("scripts",))
        r = self.root
        for link in ("data/single/overnight/x/raw", "data/single/validation_s1/raw", "data/common/field_runs/e1/tiles/t/raw"):
            p = r / link / "c4d_1_N4_img.fits"
            self.assertTrue(p.is_symlink())
            self.assertEqual(p.read_bytes(), b"pixels", link)
        self.assertTrue(os.path.isabs(os.readlink(r / "data/single/overnight/x/raw/c4d_1_N4_img.fits")))
        self.assertFalse(os.path.isabs(os.readlink(r / "data/single/validation_s1/raw/c4d_1_N4_img.fits")))
        report = r / "data/multi/bench/run/report.json"
        got = json.loads(report.read_text())
        self.assertEqual(got["raw"], "data/common/field_runs/e1/raw")
        self.assertEqual(got["abs"], f"{r}/data/single/overnight/x")
        self.assertEqual(got["other"], "metadata/field_runs")          # not a project path
        self.assertEqual(got["url"], "https://x.org/data/bench/1")    # not a project path
        self.assertEqual((r / "data/multi/bench/run/code/s2_common.py").read_text(), 'RAW = "data/common/field_runs/e1/raw"\n')
        self.assertEqual((r / "data/multi/bench/run/run.log").read_text(), "read data/field_runs/e1/raw\n")  # logs stay
        self.assertEqual((r / "data/multi/bench/run/again.sh").read_text(),
                         ".venv/bin/python scripts/decam_multi_season/tile5.py --raw data/common/field_runs/e1/raw\n")
        self.assertEqual(self.code.read_text(), 'A = "data/multi/bench/run"\n'
                         'B = ROOT / "data" / "multi" / "bench" / "run"\nC = "data/benchmark"\n')
        layout = json.loads((r / "scripts/common/data_layout.json").read_text())
        self.assertEqual(layout["data/field_runs"], "data/common/field_runs")

    def test_reseal_updates_only_path_rewrites(self):
        import hashlib
        h = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
        other = self.root / "data/bench/run/other.json"
        other.write_text('{"raw": "data/field_runs/e1/raw", "n": 1}')
        audit = self.root / "data/bench/audit.json"
        audit.write_text(json.dumps({"dir": "data/bench/run", "report": h(self.report_before),
                                     "other": h(other.read_bytes())}))   # both rewritten and hashed: a chain
        top = self.root / "data/bench/seal.json"
        top.write_text(json.dumps({"audit": h(audit.read_bytes())}))
        refactor.data_move(self.map, apply=True, root=self.root, code_roots=("scripts",))
        moved_other = self.root / "data/multi/bench/run/other.json"
        moved_other.write_text(moved_other.read_text().replace('"n": 1', '"n": 2'))   # a real edit
        refactor.reseal(apply=True, root=self.root)
        report = (self.root / "data/multi/bench/run/report.json").read_bytes()
        audit = json.loads((self.root / "data/multi/bench/audit.json").read_text())
        self.assertEqual(audit["report"], h(report))
        self.assertNotEqual(audit["other"], h(moved_other.read_bytes()))
        seal = json.loads((self.root / "data/multi/bench/seal.json").read_text())
        self.assertEqual(seal["audit"], h((self.root / "data/multi/bench/audit.json").read_bytes()))

    def test_refuses_existing_target(self):
        (self.root / "data/common/field_runs").mkdir(parents=True)
        with self.assertRaises(SystemExit):
            refactor.data_move(self.map, apply=True, root=self.root, code_roots=("scripts",))


class FollowMoves(unittest.TestCase):
    def test_bump(self):
        self.assertEqual(refactor._bump("ROOT = Path(__file__).resolve().parents[1]", 1),
                         "ROOT = Path(__file__).resolve().parents[2]")
        self.assertEqual(refactor._bump("ROOT = Path(__file__).parent.parent", 1),
                         "ROOT = Path(__file__).parent.parent.parent")
        self.assertIsNone(refactor._bump("ROOT = Path(__file__).parent", 0))


if __name__ == "__main__":
    unittest.main()
