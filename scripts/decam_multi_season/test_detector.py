"""The live detector (detector.THREE) against the run-time patches it replaced (v26_search, v27_bands). Needs the GPU."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

import v26_search  # noqa: E402
import v27_bands  # noqa: E402
from decam_multi_season import v17_gpu, v17_search  # noqa: E402
from decam_multi_season.detector import THREE, Band, Detector  # noqa: E402
from decam_multi_season.v17_search import ControlBatch, V17Config, search_v17  # noqa: E402
from test_v17_fast_gpu import WHERE  # noqa: E402
from test_v18 import sky  # noqa: E402

CFG = V17Config(static_mask=False)


def runs(layers, orders, detector=None):
    with ControlBatch(layers, detector) as batch:
        return [search_v17(layers, CFG, anti_parallax=anti, order=order, batch=batch, **WHERE)
                for order in orders for anti in (False, True)]


def patched(layers, orders):
    """The search as it ran before detector.py: v17 with its functions replaced."""
    setting = v27_bands.ARMS["three"]
    link = v17_gpu.link_seeds_gpu
    v17_gpu.link_seeds_gpu = lambda *a, **k: link(*a, k0=setting["k0"], **k)
    try:
        with v26_search.enabled(setting), v27_bands.enabled(setting):
            return runs(layers, orders)
    finally:
        v17_gpu.link_seeds_gpu = link


class TestDetector(unittest.TestCase):
    def test_same_settings(self):
        arm = v27_bands.ARMS["three"]
        self.assertEqual([[b.upper, b.spacing, b.shortlist, b.keep] for b in THREE.bands], arm["bands"])
        self.assertEqual((THREE.peaks, THREE.k0, 3), (arm["peaks"], arm["k0"], arm["planes"]))
        with self.assertRaises(ValueError):
            Detector((Band(500.0, 1.0, 10, 5), Band(400.0, 1.0, 10, 5)), 300, 3)

    def test_matches_the_patched_search(self):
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
        self.assertEqual(got, patched(layers, orders))
        self.assertEqual(got, runs(layers, orders, THREE))
        self.assertEqual(plain, runs(layers, orders))
        single = runs(layers[:1], [None, orders[2][:1]], THREE)
        self.assertEqual(single, patched(layers[:1], [None, orders[2][:1]]))


if __name__ == "__main__":
    unittest.main()
