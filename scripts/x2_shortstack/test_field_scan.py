"""CPU checks of the general field scan: reference stack agreement and the three-night rule."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from field_scan import scanner
from search import stack


def maps(rng, nights, h=61, w=71):
    m = len(nights)
    p = rng.standard_normal((m, h, w), dtype=np.float32)
    f = np.broadcast_to(rng.uniform(.1, 3, (m, 1, 1)), p.shape).astype(np.float32)
    p[:5, 20:30] = f[:5, 20:30] = np.nan
    p[2, ::7, ::5] = f[2, ::7, ::5] = np.nan
    return p, f


class TestFieldScan(unittest.TestCase):
    def test_reference_stack_irregular_nights(self):
        rng = np.random.default_rng(5)
        nights = np.array([0]*6 + [1]*5 + [2]*2 + [3]*4 + [4]*3)
        p, f = maps(rng, nights)
        shifts = rng.uniform(-5, 5, (6, len(nights), 2))
        size = 21
        with tempfile.TemporaryDirectory() as d:
            best, ids = scanner("cpu", d, size)(p, f, nights, shifts)
        h, w = p.shape[1:]
        y, x = np.mgrid[0:size, 0:size]
        xy = np.stack([x + w//2 - size//2, y + h//2 - size//2])
        ref = np.stack([stack(p.astype(float), f.astype(float), nights, xy, s)[0] for s in shifts])
        want = ref.max(0)
        np.testing.assert_allclose(best, want, rtol=2e-5, atol=2e-5)
        finite = np.isfinite(want)
        self.assertTrue(finite.mean() > .5)
        np.testing.assert_array_equal(ids[~finite], -1)

    def test_three_nights_required(self):
        rng = np.random.default_rng(6)
        nights = np.array([0]*10 + [1]*10)
        p, f = maps(rng, nights)
        with tempfile.TemporaryDirectory() as d:
            best, ids = scanner("cpu", d, 11)(p, f, nights, np.zeros((2, 20, 2)))
        self.assertTrue(np.all(best == -np.inf) and np.all(ids == -1))
        nights[-1] = 2
        with tempfile.TemporaryDirectory() as d:
            best, _ = scanner("cpu", d, 11)(p, f, nights, np.zeros((2, 20, 2)))
        self.assertTrue(np.isfinite(best).any())

    def test_margins_and_inputs(self):
        rng = np.random.default_rng(7)
        nights = np.arange(9)//3
        p, f = maps(rng, nights, 41, 41)
        with tempfile.TemporaryDirectory() as d:
            scan = scanner("cpu", d, 21)
            with self.assertRaises(ValueError):
                scan(p, f, nights, np.full((1, 9, 2), 12.))
            with self.assertRaises(ValueError):
                scan(p, f, nights[:-1], np.zeros((1, 9, 2)))
            with self.assertRaises(ValueError):
                scanner("gpu", d, 21)


if __name__ == "__main__":
    unittest.main()
