"""Tests for the speed-parity set's comparison logic. No images and no GPU."""

import json
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
sys.path.insert(0, str(Path(__file__).parent))

import parity_set as p  # noqa: E402
from decam_multi_season.v13_multiseason import SeasonLayer  # noqa: E402


def ref(**kw):
    return dict(maps="m", searches=["a", "b", "c"], cutoff=7.5, best=6.0) | kw


class ParitySet(unittest.TestCase):
    def test_exact_round_passes(self):
        got = dict(maps="m", searches=["a", "b", "c"], cutoff=7.5, bound=None)
        self.assertTrue(p.judge(ref(), got)["exact"])

    def test_early_stop_needs_a_safe_bound(self):
        got = dict(maps="m", searches=["a", "b", "c"], cutoff=None, bound=7.4)
        self.assertTrue(p.judge(ref(), got)["exact"])
        self.assertFalse(p.judge(ref(), got | {"bound": 7.6})["exact"])
        self.assertFalse(p.judge(ref(best=8.0), got)["exact"])  # a real peak passed, so stopping was wrong

    def test_mismatches_fail(self):
        got = dict(maps="m", searches=["a", "x", "c"], cutoff=7.5, bound=None)
        self.assertEqual(p.judge(ref(), got)["mismatched"], [1])
        self.assertFalse(p.judge(ref(), got | {"searches": ["a", "b"]})["exact"])
        self.assertFalse(p.judge(ref(), got | {"searches": ["a", "b", "c"], "cutoff": 7.50001})["exact"])
        self.assertEqual(p.judge(ref(), dict(maps="other"))["maps"], False)

    def test_map_digest_sees_one_value(self):
        psi = np.zeros((2, 3, 3), np.float32)
        layer = SeasonLayer(name="2016", mjd=np.array([1.0, 2.0]), psi=psi, phi=np.ones_like(psi),
                            origin_e=0.0, origin_n=0.0, pix=0.27, season_ids=np.array([2, 2]))
        before = p.map_digest([layer])
        layer.psi[1, 2, 2] = 1e-7
        self.assertNotEqual(before, p.map_digest([layer]))

    def test_full_check_refuses_an_incomplete_reference(self):
        with patch.object(p, "REF") as ref:
            ref.read_text.return_value = '{"rounds": {}}'
            with self.assertRaisesRegex(SystemExit, "no reference"):
                p.check(quick=False)

    def test_set_definition(self):
        spec = json.loads(p.SET.read_text())
        keys = [r[0] for r in p.rounds(spec)]
        self.assertEqual(len(keys), 3 * len(spec["tiles"]))
        self.assertTrue(set(spec["quick"]) <= set(keys))
        seeds = [s for t in spec["tiles"] for s in (t["far_seed"], t["near_seed"])]
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertTrue(all(type(s) is int and s > 0 for s in seeds))
        register = json.loads(Path(p.__file__).with_name("development.json").read_text())
        self.assertTrue(all(f"{t['field']}_{t['tile']}" in register for t in spec["tiles"]))
        self.assertNotIn("e2", {t["field"] for t in spec["tiles"]})


if __name__ == "__main__":
    unittest.main()
