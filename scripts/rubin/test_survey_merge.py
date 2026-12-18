"""Development runner regressions, no survey inputs or GPU needed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.rubin import brightness_scan as B
from scripts.rubin import survey_merge as M
from scripts.rubin.planet_injections import detection


class Development(unittest.TestCase):
    def test_device_before_inputs(self):
        for options in (dict(window="all"), dict(sigma="snr")):
            with self.assertRaisesRegex(ValueError, "metal"):
                M.run_patch({}, {}, "cpu", **options)

    def test_link_failure_propagates(self):
        nights = [SimpleNamespace(t=np.array([k])) for k in range(4)]
        for module, device, window in (("rubin_link_snr", "metal", "all"), ("rubin_link", "cpu", "six")):
            with patch(f"scripts.rubin.{module}.link", side_effect=ValueError("bad data")):
                with self.assertRaisesRegex(ValueError, "bad data"):
                    M.search(nights, device, 4, False, "fixed", window)

    def test_planet_can_restore_visit(self):
        visit = dict(flux_err=10 ** (-0.4 * (23.0 - 31.4)) / 5)
        self.assertIsNone(detection(visit, 23, M.S.COLOUR["g"]))
        self.assertIsNotNone(detection(visit, 23, M.PLANET_COLOURS["icegiant"]["g"]))
        self.assertIsNotNone(detection(visit, 23, M.S.COLOUR["i"]))
        self.assertIsNone(detection(visit, 23, M.PLANET_COLOURS["icegiant"]["i"]))

    def test_eligibility_and_unique_best(self):
        with TemporaryDirectory() as tmp, patch.object(M, "OUTDIR", Path(tmp)):
            (Path(tmp) / "known.json").write_text(json.dumps(dict(truth=[
                dict(obj=0, best_window=4), dict(obj=1, best_window=3)])))
            links = [dict(fakes=f, ids=[i]) for i, f in enumerate(([-1], [0, 1], [0], [0], [1]))]
            with patch.object(M.S, "merged", return_value=links) as merged:
                self.assertEqual(B.clean_sample("test", "known"), [[2]])
                merged.assert_called_once_with("test", "known", 4)

    def test_missing_both_ways(self):
        with TemporaryDirectory() as tmp, patch.object(M.S, "OUT", Path(tmp)):
            for name, index in (("a", 1), ("b", 2)):
                folder = Path(tmp) / name
                folder.mkdir()
                (folder / f"patch{index:05d}_pos.json").write_text("{}")
            result = M.compare_runs("a", "b")
            self.assertEqual(result["pos"]["missing_here"], 1)
            self.assertEqual(result["pos"]["missing_in_other"], 1)
            self.assertEqual(result["known"]["patches"], 0)

    def test_same_counts_different_ids(self):
        def result(key):
            return dict(min4=dict(controls=[dict(links=1, kept=1, ids=[[key]])]))
        self.assertTrue(M.same_result(result(0), result(0)))
        self.assertFalse(M.same_result(result(0), result(1)))
        self.assertFalse(M.same_result(result(0), {}))
