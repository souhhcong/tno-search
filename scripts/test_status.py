"""Tests for scripts/status.py. No images, GPU or network."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import status


class Status(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "scripts").mkdir()
        self.code = self.root / "scripts" / "a.py"
        self.code.write_text("x = 1\n")
        self.sha = hashlib.sha256(self.code.read_bytes()).hexdigest()

    def put(self, path, value):
        out = self.root / "data" / path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(value))

    def test_both_report_formats(self):
        self.assertEqual(status.outcome({"verdict": {"checks": {"a": True, "b": False}, "passed": False}}), (False, ["b"]))
        self.assertEqual(status.outcome({"criteria": {"a": True}, "pass": True}), (True, []))
        self.assertEqual(status.outcome({}), (None, []))

    def test_field_validation(self):
        folder = self.root / "scripts/common"
        folder.mkdir()
        self.code.rename(folder / "a.py")
        self.assertEqual(status.changed_files({"code": {"common/a.py": self.sha}}, self.root), ([], 1))
        counts = dict(base=12, new=10, fakes=30)
        report = dict(criteria={"near": False}, passed=False, paired=dict(main=counts, near=counts))
        self.assertEqual(status.outcome(report), (False, ["near"]))
        self.assertIn("near 12 -> 10 of 30", status.fakes(report))
        base = "decam_multi_season/bench/validate_field"
        self.put(f"{base}/freeze.json", {"tiles": {"t1": dict(main=[1], near=[2], context="t2")}})
        for seed in (0, 1, 2):
            self.put(f"{base}/t1/tile_{seed}.json", {})
            self.assertEqual(status.tests(self.root)[0]["tiles"], (0, 1))
            self.put(f"{base}/t1/field_{seed}.json", {})
        self.assertEqual(status.tests(self.root)[0]["tiles"], (1, 1))

    def test_unfinished_test_is_not_a_result(self):
        self.put("decam_multi_season/bench/evaluate_new/freeze.json", {"tiles": {"t1": {}, "t2": {}}, "code_hashes": {"scripts/a.py": self.sha}})
        self.put("decam_multi_season/bench/evaluate_new/t1/report.json", {})
        (row,) = status.tests(self.root)
        self.assertFalse(row["done"])
        self.assertEqual(row["tiles"], (1, 2))
        self.assertEqual((row["changed"], row["frozen"]), ([], 1))

    def test_holdout_git_provenance(self):
        import io
        from contextlib import redirect_stdout

        self.put("decam_multi_season/bench/holdout_v40/freeze.json", {
            "tiles": {"t1": {}},
            "git": {"head": "abcdef1234567890", "dirty": False},
        })
        (row,) = status.tests(self.root)
        self.assertEqual(row["name"], "holdout_v40")
        self.assertEqual(row["git"]["head"], "abcdef1234567890")
        buf = io.StringIO()
        with redirect_stdout(buf):
            status.show_test(row)
        self.assertIn("git abcdef1234", buf.getvalue())
        self.assertNotIn("dirty", buf.getvalue())

    def test_edited_and_missing_code_is_reported(self):
        freeze = {"sha256": {"scripts/a.py": self.sha, "scripts/gone.py": self.sha}, "images": {"2016": "0" * 64}}
        self.assertEqual(status.changed_files(freeze, self.root), (["scripts/gone.py"], 2))
        self.code.write_text("x = 2\n")
        self.assertEqual(status.changed_files(freeze, self.root), (["scripts/a.py", "scripts/gone.py"], 2))

    def test_regrouped_hash_must_match(self):
        folder = self.root / "scripts/decam_multi_season"
        folder.mkdir()
        moved = folder / "a.py"
        self.code.rename(moved)
        freeze = {"sha256": {"scripts/bench/a.py": self.sha}}
        self.assertEqual(status.changed_files(freeze, self.root), ([], 1))
        moved.write_text("changed")
        self.assertEqual(status.changed_files(freeze, self.root), (["scripts/bench/a.py"], 1))

    def test_comparisons_label_distance_and_reference(self):
        report = dict(version="v18", pooled=dict(base=366, new=446, fakes=600),
                      against={"v17": {"near": dict(base=442, new=456, fakes=600)}})
        self.assertIn("250–2000 AU vs v10 366 -> 446", status.fakes(report))
        self.assertIn("180–250 AU vs v17 442 -> 456", status.fakes(report))

    def test_search_counts_only_planned_tiles(self):
        self.put("decam_multi_season/multiseason_x/tiles.json", [{"field": "e1", "tile": "t+00+00"}, {"field": "e1", "tile": "t+01+00"}])
        self.put("decam_multi_season/multiseason_x/e1_t+00+00/result.json", {})
        self.put("decam_multi_season/multiseason_x/test/result.json", {})
        self.assertEqual(status.searches(self.root), [("multiseason_x", 1, 2)])

    def test_jobs_skip_shells_and_itself(self):
        text = "\n".join((
            " 10 01:00 .venv/bin/python -B scripts/decam_multi_season/evaluate_v17_v2.py run",
            " 11 01:00 /bin/zsh -c python scripts/status.py",
            " 12 01:00 python3 scripts/status.py",
            " 13 01:00 python3 -m unittest discover -s scripts",
            " 14 01:00 python3 /elsewhere/server.py",
        ))
        self.assertEqual([j[0] for j in status.parse_jobs(text, own=12)], [10, 13])


if __name__ == "__main__":
    unittest.main()
