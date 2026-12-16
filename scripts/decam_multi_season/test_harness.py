"""Tests for scripts/decam_multi_season/harness.py. No images and no GPU."""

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

from decam_multi_season import harness as h

PLANS = Path(h.__file__).parent / "plans"


class Harness(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = json.loads((PLANS / "evaluation_3.json").read_text())

    def load(self, plan):
        path = self.root / "plan.json"
        path.write_text(json.dumps(plan))
        return h.load_plan(path)

    def test_saved_plans_load(self):
        for path in PLANS.glob("*.json"):
            self.assertTrue(h.tiles(h.load_plan(path)))

    def test_bad_plans_are_refused(self):
        for change in (
            lambda p: p["tiles"][0].update(field="e2"),
            lambda p: p["tiles"][0].update(seeds=[1, 2, 3]),
            lambda p: p["criteria"].update(x={"rule": "more_fakes", "group": "all"}),
            lambda p: p["criteria"].update(x={"rule": "depth", "group": "nearby", "min_gain": 0.1}),
            lambda p: p.pop("pick_rule"),
            lambda p: p["criteria"].update(x={"rule": "more_fakes", "group": "near", "p_below": 0.05, "against": "compare"}),
            lambda p: p.update(compare={"version": p["version"], "preset": p["preset"]}),
        ):
            plan = copy.deepcopy(self.plan)
            change(plan)
            with self.assertRaises(SystemExit):
                self.load(plan)

    def test_freeze_covers_what_a_run_uses(self):
        files = h.code_files()
        for name in ("decam_multi_season/harness.py", "decam_multi_season/tile5.py", "decam_multi_season/metrics.py",
                     "decam_multi_season/v13_gpu.py", "decam_multi_season/v13_multiseason.py",
                     "decam_multi_season/v13_metal.metal", "decam_multi_season/v17_kernel.c",
                     "decam_multi_season/v11_algos.py", "common/v16_process.py", "common/v10_process.py",
                     "common/v10_gpu.py", "common/v9/code/refine.py", "common/v9/code/stack_kernel.c", "common/orbits.py"):
            self.assertIn(f"scripts/{name}", files)

    def test_any_change_after_the_freeze_stops_the_run(self):
        doc = dict(plan=self.plan, tiles={}, sha256={"scripts/a.py": "1", "scripts/b.py": "2"})
        folder = self.root / self.plan["folder"]
        folder.mkdir()
        (folder / "freeze.json").write_text(json.dumps({"created_at": "now"} | doc))
        with mock.patch.object(h.t5, "BENCH", self.root):
            with mock.patch.object(h, "protocol", return_value=doc):
                h.check_frozen(self.plan)
            edited = doc | {"sha256": {"scripts/a.py": "1", "scripts/b.py": "3"}}
            with mock.patch.object(h, "protocol", return_value=edited), self.assertRaisesRegex(SystemExit, "scripts/b.py"):
                h.check_frozen(self.plan)

    def test_used_tiles_are_found(self):
        for folder, doc in (("validate_old", {"tile": "x1/t+01+01"}), ("evaluate_old", {"tiles": {"x2_t-03+01": {}}})):
            (self.root / folder).mkdir()
            (self.root / folder / "freeze.json").write_text(json.dumps(doc))
        with mock.patch.object(h.t5, "BENCH", self.root), mock.patch.object(h.t5, "TILES", {}):
            self.assertEqual(h.used_before(self.plan), {"x1_t+01+01": ["validate_old"], "x2_t-03+01": ["evaluate_old"]})

    def test_reports_from_older_scripts_are_not_overwritten(self):
        folder = self.root / self.plan["folder"]
        folder.mkdir()
        (folder / "freeze.json").write_text(json.dumps({"code_hashes": {}}))
        (folder / "report.json").write_text("{}")
        with mock.patch.object(h.t5, "BENCH", self.root):
            for action in (h.report, h.run):
                with self.assertRaises(SystemExit):
                    action(self.plan)
        self.assertEqual((folder / "report.json").read_text(), "{}")

    def test_rules(self):
        mag = np.linspace(23, 26, 200)
        base, new = mag < 24.5, mag < 24.8
        groups = {"all": h.paired(base, new, mag), "lt3_seasons": h.paired(new, base, mag)}
        rows = [groups["all"], groups["all"]]
        judge = lambda **rule: h.judge(rule, groups, rows, clean=2)  # noqa: E731
        self.assertTrue(judge(rule="more_fakes", group="all", p_below=0.05))
        self.assertFalse(judge(rule="more_fakes", group="lt3_seasons", p_below=0.05))
        self.assertTrue(judge(rule="depth", group="all", min_gain=0.1))
        self.assertFalse(judge(rule="depth", group="all", min_gain=0.5))
        self.assertTrue(judge(rule="not_worse", group="all", p_at_least=0.05, min_ratio=0.95))
        self.assertFalse(judge(rule="not_worse", group="lt3_seasons", p_at_least=0.05))
        self.assertTrue(judge(rule="clean_sky", max_peaks=2))
        self.assertFalse(judge(rule="clean_sky", max_peaks=1))
        self.assertTrue(judge(rule="steady", min_better=2))
        rows.append(groups["lt3_seasons"])
        self.assertFalse(judge(rule="steady", min_better=2))


if __name__ == "__main__":
    unittest.main()
