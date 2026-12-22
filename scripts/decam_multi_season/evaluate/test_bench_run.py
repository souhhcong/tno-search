"""Offline tests for dev_tiles.py and bench_run.py. No images, GPU, or network."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()

import bench_run as br  # noqa: E402
import dev_tiles  # noqa: E402
import results  # noqa: E402
from metrics import paired  # noqa: E402


class DevTilesTest(unittest.TestCase):
    def test_exact_and_field_level_retirement(self):
        reg = dev_tiles.Registry({"c2": "all retired", "x1_*": "wildcard", "e1_t-04+02": "tuning"})
        self.assertIn("e1_t-04+02", reg)
        self.assertNotIn("e1_t+00+00", reg)
        self.assertIn("c2_t+00+00", reg)
        self.assertIn("c2_t-05+03", reg)
        self.assertIn("x1_t+02+02", reg)
        self.assertNotIn("x3_t+00+00", reg)

    def test_retire_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dev.json"
            path.write_text("{}\n")
            added = dev_tiles.retire(["e1_t+01+01", "c2"], "test", path=path)
            self.assertEqual(added, ["e1_t+01+01", "c2"])
            added_again = dev_tiles.retire(["e1_t+01+01", "x3_t+00+00"], "test", path=path)
            self.assertEqual(added_again, ["x3_t+00+00"])
            reg = dev_tiles.load(path)
            self.assertTrue(dev_tiles.is_retired("c2_t+99+99", reg))
            self.assertTrue(dev_tiles.is_retired("x3_t+00+00", reg))


class BenchRunTest(unittest.TestCase):
    def _valid_plan(self):
        return {
            "folder": "holdout_v40",
            "ref": "v23",
            "cand": "v27_three",
            "pick_rule": "Two unused 3-season tiles spanning E1 and X3.",
            "tiles": {
                "e1_t+09+09": {"main": [101, 102], "near": [103, 104]},
            },
            "criteria": {
                "main_min_ratio": 0.98,
                "main_p_worse_min": 0.05,
                "near_min_ratio": 0.95,
                "max_extra_clean_peaks": 1,
                "min_speedup": 5.0,
            },
        }

    def test_validate_holdout_plan(self):
        reg = dev_tiles.Registry({"c2": "retired", "e1_t-04+02": "tuning"})
        with tempfile.TemporaryDirectory() as tmp:
            bench = Path(tmp)
            good = br.validate_holdout_plan(self._valid_plan(), bench_dir=bench, reg=reg)
            self.assertEqual(good["shuffles"], 30)
            self.assertEqual(good["fakes_per_round"], 150)

            bad_cases = [
                lambda p: p["tiles"].update({"e2_t+00+00": {"main": [1], "near": [2]}}),
                lambda p: p["tiles"].update({"c2_t+00+00": {"main": [1], "near": [2]}}),
                lambda p: p["tiles"].update({"e1_t-04+02": {"main": [1], "near": [2]}}),
                lambda p: p.update(criteria={}),
                lambda p: p.update(pick_rule="  "),
                lambda p: p["tiles"]["e1_t+09+09"].update(main=[101, 101]),
                lambda p: p["tiles"]["e1_t+09+09"].update(near=[0]),
                lambda p: p["tiles"]["e1_t+09+09"].update(near=[101]),
            ]
            for mutate in bad_cases:
                plan = copy.deepcopy(self._valid_plan())
                mutate(plan)
                with self.assertRaises(SystemExit):
                    br.validate_holdout_plan(plan, bench_dir=bench, reg=reg)

    def test_freeze_git_provenance_and_resume_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "holdout_v40"
            plan_path = Path(tmp) / "plan.json"
            plan = br.validate_holdout_plan(self._valid_plan(), bench_dir=Path(tmp), reg=dev_tiles.Registry())
            plan_path.write_text(json.dumps(plan))

            dirty_prov = {"head": "1111111111", "branch": "main", "dirty": True, "status": ["M a.py"]}
            clean_prov = {"head": "1111111111", "branch": "main", "dirty": False, "status": []}
            other_prov = {"head": "2222222222", "branch": "main", "dirty": False, "status": []}

            with mock.patch.object(br, "git_provenance", return_value=dirty_prov):
                with self.assertRaisesRegex(SystemExit, "dirty"):
                    br.load_or_create_freeze(out_dir, plan_path, plan)

            with mock.patch.object(br, "git_provenance", return_value=clean_prov):
                freeze = br.load_or_create_freeze(out_dir, plan_path, plan)
                self.assertEqual(freeze["git"]["head"], "1111111111")
                # Same plan and HEAD resumes cleanly
                resumed = br.load_or_create_freeze(out_dir, plan_path, plan)
                self.assertEqual(resumed["plan_sha256"], freeze["plan_sha256"])

            with mock.patch.object(br, "git_provenance", return_value=other_prov):
                with self.assertRaisesRegex(SystemExit, "git HEAD changed"):
                    br.load_or_create_freeze(out_dir, plan_path, plan)

            plan_path.write_text(json.dumps(plan | {"pick_rule": "changed"}))
            with mock.patch.object(br, "git_provenance", return_value=clean_prov):
                with self.assertRaisesRegex(SystemExit, "plan changed"):
                    br.load_or_create_freeze(out_dir, plan_path, plan)

            (out_dir / "report.json").write_text("{}\n")
            with self.assertRaisesRegex(SystemExit, "locked"):
                br.load_or_create_freeze(out_dir, plan_path, plan)

    def test_cache_key_changes_with_settings(self):
        k1 = br.cache_key(10, 150, br.DEFAULT_DIST_AU)
        k2 = br.cache_key(30, 150, br.DEFAULT_DIST_AU)
        k3 = br.cache_key(10, 100, br.DEFAULT_DIST_AU)
        self.assertNotEqual(k1, k2)
        self.assertNotEqual(k1, k3)

    def test_score_run_and_markdown(self):
        rounds = {
            ("t1", "v23", 0): {"seconds": 10.0, "covered": 1.0, "parts": {"real": [], "anti": [{"score": 5.0}], "shuffle_0": [{"score": 6.0}]}},
            ("t1", "v27_three", 0): {"seconds": 1.5, "covered": 1.0, "parts": {"real": [{"score": 6.5}], "anti": [{"score": 5.0}], "shuffle_0": [{"score": 6.0}]}},
            ("t1", "v23", 1): {"seconds": 1.0, "covered": 1.0, "parts": {"real": [{"score": 9.0, "e0": 0.0, "n0": 0.0}]}},
            ("t1", "v27_three", 1): {"seconds": 1.0, "covered": 1.0, "parts": {"real": [{"score": 9.0, "e0": 0.1, "n0": 0.0}]}},
            ("t1", "v23", 2): {"seconds": 1.0, "covered": 1.0, "parts": {"real": [{"score": 9.0, "e0": 1.0, "n0": 1.0}]}},
            ("t1", "v27_three", 2): {"seconds": 1.0, "covered": 1.0, "parts": {"real": [{"score": 9.0, "e0": 1.0, "n0": 1.0}]}},
        }
        tile_fakes = {
            "t1": {
                "main": [{"seed": 1, "e0": 0.0, "n0": 0.0, "mag_r": 24.0}],
                "near": [{"seed": 2, "e0": 1.0, "n0": 1.0, "mag_r": 24.5}],
            }
        }
        result = br.score_run(
            name="holdout_test",
            ref_arm="v23",
            cand_arm="v27_three",
            tiles_spec={"t1": {"main": [1], "near": [2]}},
            tile_fakes=tile_fakes,
            load_round=lambda t, a, s: rounds[(t, a, s)],
            shuffles=1,
            criteria={"main_min_ratio": 0.98, "near_min_ratio": 0.95, "max_extra_clean_peaks": 1, "min_speedup": 5.0},
        )
        self.assertTrue(result["passed"])
        self.assertGreater(result["median_speedup"], 6.0)
        md = br.format_markdown(result)
        self.assertIn("**Verdict:** PASS", md)
        self.assertIn("| main | 1 / 1 | 1 / 1 |", md)
        self.assertIn("| `t1` |", md)
        rows = br.result_rows(result | {"git": {"head": "0123456789"}}, {"shuffles": 1, "dist_au": br.DEFAULT_DIST_AU})
        self.assertEqual([(r["test"], r["method"], r["result"], r["found"], r["au"]) for r in rows], [
            ("holdout_test", "v23", "", 1, "250-2000"), ("holdout_test", "v27_three", "pass", 1, "250-2000"),
            ("holdout_test, near", "v23", "", 1, "180-250"), ("holdout_test, near", "v27_three", "pass", 1, "180-250")])
        self.assertEqual((rows[1]["seconds"], rows[1]["commit"]), (1.5, "0123456"))
        self.assertLessEqual(set(rows[0]), set(results.COLUMNS))


class PairedTest(unittest.TestCase):
    def test_gains_and_losses(self):
        base = np.array([True] * 10 + [False] * 10)
        new = np.array([True] * 18 + [False] * 2)
        out = paired(base, new, np.linspace(23, 25, 20))
        self.assertEqual((out["fakes"], out["base"], out["new"], out["gained"], out["lost"]), (20, 10, 18, 8, 0))
        self.assertAlmostEqual(out["p"], 0.5**8)
        self.assertEqual(out["p_worse"], 1.0)


if __name__ == "__main__":
    unittest.main()
