"""The table of results: complete, consistent, and safe to add to. No research data needed."""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import results  # noqa: E402


class Table(unittest.TestCase):
    def test_rows_make_sense(self):
        rows = results.read()
        keys = [(r["test"], r["method"]) for r in rows]
        self.assertEqual(len(keys), len(set(keys)))
        for r in rows:
            with self.subTest(test=r["test"], method=r["method"]):
                self.assertEqual(tuple(r), results.COLUMNS)
                self.assertIn(r["stage"], results.STAGES)
                self.assertIn(r["result"], ("", "pass", "fail"))
                self.assertIn(r["false_basis"], ("", "set", "measured"))
                self.assertLessEqual(int(r["found"]), int(r["fakes"]))
                self.assertEqual(bool(r["false_alarms"]), bool(r["shuffled_deg2"]))
                self.assertEqual(bool(r["seconds"]), bool(r["timed"]))
                self.assertNotIn("e2", r["field"].lower().split())
                if r["source"]:
                    self.assertTrue((results.TABLE.parent/r["source"].split("#")[0]).exists(), r["source"])

    def test_rows_of_a_test_share_their_fakes(self):
        for name, group in results.tests(results.read()):
            with self.subTest(test=name):
                self.assertEqual(len({(r["fakes"], r["au"], r["mag"], r["field"]) for r in group}), 1)

    def test_recording_twice_replaces_the_row(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"results.csv"
            shutil.copy(results.TABLE, path)
            before = results.read(path)
            row = {"test": "new", "method": "a", "fakes": 10, "found": 4, "false_alarms": 1, "shuffled_deg2": 2.}
            results.record([row], path)
            results.record([row | {"found": 5}], path)
            after = results.read(path)
            self.assertEqual(after[:-1], before)
            self.assertEqual((after[-1]["found"], after[-1]["note"]), ("5", ""))
            self.assertEqual((results.share(after[-1]), results.false_rate(after[-1])), (.5, .5))
            with self.assertRaises(ValueError):
                results.record([{"test": "new", "method": "a", "speed": 1}], path)

    def test_both_views_show_every_method(self):
        rows = results.read()
        text, page = results.as_text(rows), results.as_html(rows)
        for r in rows:
            self.assertIn(r["method"], text)
            self.assertIn(r["method"], page)


if __name__ == "__main__":
    unittest.main()
