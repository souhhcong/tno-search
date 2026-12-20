"""Offline tests for production v33_field integration in multiseason_search_v27.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()

from decam_multi_season import multiseason_search_v17 as v17  # noqa: E402
from decam_multi_season import multiseason_search_v27 as v27  # noqa: E402


class V33ProductionTest(unittest.TestCase):
    def setUp(self):
        self.rows = {
            "e1_t+00+01": {"field": "e1", "tile": "t+00+01", "seasons": 3, "ra": 10.0, "dec": -44.0},
            "e1_t+03+03": {"field": "e1", "tile": "t+03+03", "seasons": 3, "ra": 10.5, "dec": -43.5},
            "e1_t-04+02": {"field": "e1", "tile": "t-04+02", "seasons": 5, "ra": 9.5, "dec": -44.0},
            "c1_t+00+00": {"field": "c1", "tile": "t+00+00", "seasons": 3, "ra": 20.0, "dec": -40.0},
            "c1_t+01+00": {"field": "c1", "tile": "t+01+00", "seasons": 3, "ra": 20.2, "dec": -40.0},
            "s1_t+00+02": {"field": "s1", "tile": "t+00+02", "seasons": 1, "ra": 30.0, "dec": -30.0},
        }

    def test_auto_routes_multi_tile_3season_to_v33(self):
        v33, single = v27.partition_work(self.rows, ["e1_t+00+01", "e1_t+03+03", "e1_t-04+02", "s1_t+00+02"])
        self.assertEqual([r["tile"] for r in v33["e1"]], ["t+00+01", "t+03+03"])
        self.assertEqual(single, ["e1_t-04+02", "s1_t+00+02"])

        # Single 3-season tile without --field uses per-tile builder
        v33_one, single_one = v27.partition_work(self.rows, ["c1_t+00+00"])
        self.assertEqual(v33_one, {})
        self.assertEqual(single_one, ["c1_t+00+00"])

    def test_field_selection_and_bare_tile_names(self):
        v33, single = v27.partition_work(self.rows, [], field="c1")
        self.assertEqual([r["tile"] for r in v33["c1"]], ["t+00+00", "t+01+00"])
        self.assertEqual(single, [])

        v33_sub, single_sub = v27.partition_work(self.rows, ["t+00+00"], field="c1")
        self.assertEqual([r["tile"] for r in v33_sub["c1"]], ["t+00+00"])
        self.assertEqual(single_sub, [])

    def test_mode_v33_and_tile_and_e2_guard(self):
        v33, single = v27.partition_work(self.rows, ["c1_t+00+00", "c1_t+01+00"], mode="tile")
        self.assertEqual(v33, {})
        self.assertEqual(single, ["c1_t+00+00", "c1_t+01+00"])

        with self.assertRaisesRegex(SystemExit, "3-season"):
            v27.partition_work(self.rows, ["e1_t-04+02"], mode="v33")

        with self.assertRaisesRegex(SystemExit, "sealed"):
            v27.partition_work(self.rows, [], field="e2")

        with self.assertRaisesRegex(SystemExit, "sealed"):
            v27.partition_work(self.rows, ["e2_t+00+00"])

    def test_run_v33_field_skips_completed_tiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for t in ("t+00+00", "t+01+00"):
                p = out / f"c1_{t}" / "result.json"
                p.parent.mkdir(parents=True)
                p.write_text(json.dumps({"field": "c1", "tile": t, "builder": "v33_field", "found": []}))
            with mock.patch("v33_field.engine") as eng:
                res = v27.run_v33_field("c1", [self.rows["c1_t+00+00"], self.rows["c1_t+01+00"]], output=out)
                eng.assert_not_called()
            self.assertEqual(len(res), 2)

    def test_c1_registered_in_v17_others(self):
        self.assertIn("c1", v17.OTHERS)
        self.assertEqual(v17.OTHERS["c1"][0][0], "15_17")


if __name__ == "__main__":
    unittest.main()
