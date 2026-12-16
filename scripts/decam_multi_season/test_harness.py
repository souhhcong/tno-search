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
        self.plan = json.loads((PLANS / "example.json").read_text())
        self.plan.pop("orbit_mode")  # exercise legacy report loading and new-plan rejection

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

    def test_empty_or_duplicate_samples_are_refused(self):
        for change in (
            lambda p: p.update(tiles=[]),
            lambda p: p.update(criteria={}),
            lambda p: p.update(pick_rule=" "),
            lambda p: p["criteria"]["more_fakes"].update(p_below=2),
            lambda p: p["criteria"]["clean_sky"].update(max_peaks="many"),
            lambda p: p["tiles"].append(p["tiles"][0]),
            lambda p: p["tiles"][0].update(seeds=[1, 1, 1, 1]),
            lambda p: p["tiles"][0].update(seeds=[0, 1, 2, 3]),
            lambda p: p["tiles"][0].update(near_seeds=[0]),
            lambda p: p["tiles"][0].update(near_seeds=[4, 4]),
            lambda p: p["tiles"][0].update(near_seeds=p["tiles"][0]["seeds"][:1]),
            lambda p: p["tiles"][0].update(raw_2016="common/field_runs/e2/raw"),
        ):
            plan = copy.deepcopy(self.plan)
            change(plan)
            with self.subTest(change=change), self.assertRaises(SystemExit):
                self.load(plan)
        with self.assertRaisesRegex(SystemExit, "criterion"):
            h.summarize(self.plan | {"criteria": {}})

    def test_fresh_plan_can_check_and_freeze_once(self):
        plan = self.plan | {"orbit_mode": "gravity"}
        with (mock.patch.object(h.t5, "BENCH", self.root), mock.patch.object(h.t5, "TILES", {}),
              mock.patch.object(h, "use"), mock.patch.object(h, "image_list", return_value="2:fixture"),
              mock.patch.object(h, "check_disk_reserve", return_value=30_000_000_000)):
            h.check(plan)
            h.freeze(plan)
            h.check_frozen(plan)
            with self.assertRaisesRegex(SystemExit, "already frozen"):
                h.freeze(plan)

    def test_preflight_blocks_before_image_access(self):
        with mock.patch.object(h.t5, "BENCH", self.root), mock.patch.object(h, "raw_for") as raw:
            for action in (h.check, h.freeze):
                with self.assertRaisesRegex(SystemExit, "gravity"):
                    action(self.plan)
                with mock.patch.object(h, "used_before", return_value={"x1_t+01+01": ["old"]}):
                    with self.assertRaisesRegex(SystemExit, "already used"):
                        action(self.plan | {"orbit_mode": "gravity"})
            raw.assert_not_called()
            self.assertFalse((self.root / self.plan["folder"]).exists())

    def test_development_tiles_remain_retired(self):
        with mock.patch.object(h.t5, "BENCH", self.root), mock.patch.object(h.t5, "TILES", {}):
            self.assertIn("development", h.history()["s1_t+00+02"])

    def test_empty_group_cannot_pass_parity(self):
        rule = dict(rule="not_worse", group="lt3_seasons", p_at_least=.05)
        self.assertFalse(h.judge(rule, {"lt3_seasons": {"fakes": 0}}, [], 0))

    def test_gpu_limit_stops_before_processing(self):
        tile = next(iter(h.tiles(self.plan).values()))
        (self.root / "plan.json").write_text(json.dumps([[i, {"ifilter": "r"}] for i in range(33)]))
        with (mock.patch.object(h.t5, "ROOT", self.root), mock.patch.object(h.t5, "LAYERS", ("2016",)),
              mock.patch.object(h, "raw_for", return_value=self.root), mock.patch.object(h.t5, "stage"),
              mock.patch.object(h, "check_disk_reserve"), mock.patch.object(h.bp, "_run_process") as process):
            with self.assertRaisesRegex(SystemExit, "GPU median"):
                h.build_round(tile, 0, {})
            process.assert_not_called()

    def test_cache_labels(self):
        (self.root / "truth.json").write_text('{"meta":{"color_mode":"kbo"}}')
        meta = dict(color_mode="kbo", orbit_mode="sun")
        h.t5.check_map_metadata(self.root, dict(meta=meta))
        with self.assertRaisesRegex(SystemExit, "cached simulation"):
            h.t5.check_map_metadata(self.root, dict(meta=meta | {"orbit_mode": "gravity"}))

    def test_rescore_translates_only_paths_and_keeps_report(self):
        plan = self.load(self.plan)
        folder = self.root / plan["folder"]
        folder.mkdir()
        frozen = copy.deepcopy(plan)
        frozen["tiles"][0]["raw_2016"] = frozen["tiles"][0]["raw_2016"].removeprefix("decam_single_season/")
        (folder / "freeze.json").write_text(json.dumps({"plan": frozen}))
        report = folder / "report.json"
        report.write_text("original")
        result = dict(tiles=[], groups={}, near_180_250={}, clean_peaks={}, verdict=dict(checks={}, passed=False))
        with mock.patch.object(h.t5, "BENCH", self.root), mock.patch.object(h, "summarize", return_value=result):
            h.report(plan)
            with self.assertRaises(SystemExit):
                h.report(plan | {"pick_rule": "changed"})
            with self.assertRaises(SystemExit):
                h.report(plan, save=True)
        self.assertEqual(report.read_text(), "original")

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
