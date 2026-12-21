"""The live detector (detector.THREE) against saved results on a synthetic sky. Needs the GPU.

test_detector.json was saved from v27_three as validated, before detector.py replaced its run-time patches.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

from decam_multi_season import v17_search  # noqa: E402
from decam_multi_season.detector import THREE, Band, Detector  # noqa: E402
from decam_multi_season.v17_search import ControlBatch, V17Config, search_v17  # noqa: E402
from test_v17_fast_gpu import WHERE  # noqa: E402
from test_v18 import sky  # noqa: E402

CFG = V17Config(static_mask=False)


def runs(layers, orders, detector=None):
    with ControlBatch(layers, detector) as batch:
        return [search_v17(layers, CFG, anti_parallax=anti, order=order, batch=batch, **WHERE)
                for order in orders for anti in (False, True)]


def rows(results):
    return [[[c[k] for k in ("score", "e0", "n0", "ve", "vn", "dist_au")] for c in found] for found in results]


class TestDetector(unittest.TestCase):
    def assert_saved(self, name, results):
        saved = json.loads(Path(__file__).with_suffix(".json").read_text())[name]
        got = rows(results)
        self.assertEqual([len(found) for found in got], [len(found) for found in saved])
        for a, b in zip(got, saved, strict=True):
            np.testing.assert_allclose(np.reshape(a, (-1, 6)), np.reshape(b, (-1, 6)), rtol=1e-6)

    def test_overlapping_bands_are_refused(self):
        with self.assertRaises(ValueError):
            Detector((Band(500.0, 1.0, 10, 5), Band(400.0, 1.0, 10, 5)), 300, 3)

    def test_matches_the_saved_search(self):
        rng = np.random.default_rng(8)
        layers = [replace(L, psi=1.9 * L.psi + rng.normal(size=L.psi.shape).astype(np.float32)) for L in sky(0.0)]
        orders = [None, [[1, 0, *range(2, len(L.mjd))] for L in layers],
                  [rng.permutation(len(L.mjd)).tolist() for L in layers]]
        before = {k: getattr(v17_search, k) for k in dir(v17_search)}
        plain = runs(layers, orders)
        got = runs(layers, orders, THREE)
        self.assertGreater(len(got[0]), 0)
        self.assertNotEqual(got, plain)
        self.assertEqual(before, {k: getattr(v17_search, k) for k in dir(v17_search)})
        self.assert_saved("all_seasons", got)
        self.assertEqual(got, runs(layers, orders, THREE))
        self.assertEqual(plain, runs(layers, orders))
        single = runs(layers[:1], [None, orders[2][:1]], THREE)
        self.assert_saved("one_season", single)


if __name__ == "__main__":
    unittest.main()
