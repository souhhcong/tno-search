"""Numerical checks for the native search and targeted stamp scan."""
import sys
from pathlib import Path
import unittest

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from fast_stack import prepare, search
from known_fast import family
from refine import refine, extended, grid_tracks, subpixel
from s2_common import offsets
from known_score import per_night


class StackTest(unittest.TestCase):
    def test_both_signs_and_tile_boundary(self):
        rng = np.random.default_rng(42)
        f = rng.uniform(size=(6, 11, 141))
        p = rng.normal(size=f.shape)
        p[0, 3, 4] = np.nan
        f[:, :, :6] = 0
        shifts = rng.integers(-2, 3, (13, 2, 6))
        for cap in (4, None):
            a, b = prepare(p, f, cap)
            result = search(a, b, shifts, 2, 2, 137, 7, threads=3)
            scores = []
            for dx, dy in shifts:
                k, y, x = np.ogrid[:6, :7, :137]
                loc = k, 2+y+dy[:, None, None], 2+x+dx[:, None, None]
                weight = b[loc].sum(0)
                scores.append(a[loc].sum(0)/np.sqrt(np.maximum(weight, 1e-30)))
            for sign, (score, index) in result.items():
                ref = sign*np.array(scores)
                ref[:, :, :2] = -np.inf
                np.testing.assert_allclose(score, ref.max(0), atol=2e-6)
                np.testing.assert_array_equal(index, ref.argmax(0))
        with self.assertRaises(ValueError):
            search(a, b, shifts, 0, 0, 137, 7)

    def test_coarse_grid_geometry(self):
        mjd = 57702.0 + np.array([-21, -18, -14, -8, -7, 0, 7, 16, 21])
        paths, params, models = grid_tracks(mjd, 57702., 1., 1.)
        np.testing.assert_array_equal(paths, np.rint(models))
        self.assertEqual(len(paths), len(np.unique(paths.reshape(len(paths), -1), axis=0)))
        for i in (0, len(paths)//2, len(paths)-1):
            inv, ve, vn = params[i]
            expected = offsets(mjd, 57702., inv) + (mjd-57702.)[:, None]*[ve, vn]
            np.testing.assert_allclose(models[i], expected.T*[[-1], [1]])

    def test_refine_both_signs_and_shape(self):
        dt = np.arange(-3, 4, dtype=float)
        y, x = np.mgrid[:40, :40]
        p = np.array([3*np.exp(-((x-21)**2+(y-19)**2)/6) for _ in dt])
        f = np.ones_like(p)
        for sign in (1, -1):
            args = dt, .5, np.array([[20, 20]]), np.zeros((1, 2, len(dt))), np.zeros((1, 2)), sign
            score, pos, vel, _, _, track = refine(sign*p, f, *args)
            np.testing.assert_array_equal(pos, [[21, 19]])
            np.testing.assert_array_equal(vel, [[0, 0]])
            np.testing.assert_allclose(score, 3*np.sqrt(7))
            self.assertFalse(extended(sign*p, f, track, .5, sign, 1.6)[0])
            self.assertTrue(extended(sign*f, f, track, .5, sign, 1.6)[0])
            missing = f.copy()
            missing[:3] = 0
            self.assertTrue(np.isneginf(refine(sign*p, missing, *args)[0][0]))

    def test_subpixel_motion_and_halo(self):
        dt = np.arange(-3, 4, dtype=float)
        y, x = np.mgrid[:40, :40]
        p = np.array([3*np.exp(-((x-20.5-t/6)**2+(y-19.75)**2)/7) for t in dt])
        f = np.ones_like(p)
        ref = np.array([[20, 20]])
        for sign in (-1, 1):
            args = dt, .5, ref, np.zeros((1, 2, len(dt))), np.zeros((1, 2)), sign
            score, pos, vel, _, _, tracks = subpixel(sign*p, f, *args)
            np.testing.assert_allclose(pos, [[20.5, 19.75]], atol=.13)
            np.testing.assert_allclose(vel, [[1/12, 0]], atol=.022)
            self.assertGreater(score[0], 7.8)
            halo = np.ones_like(p)
            halo[np.arange(len(dt)), tracks[0, 1], tracks[0, 0]] = 4
            self.assertTrue(extended(sign*halo, f, tracks, .5, sign, 1.6, .2)[0])
            self.assertFalse(extended(sign*halo, f, tracks, .5, sign, 1.6)[0])
            self.assertTrue(np.isneginf(subpixel(sign*p, f*0, *args)[0][0]))

    def test_family_matches_original_grid(self):
        rng = np.random.default_rng(15)
        f = rng.uniform(size=(6, 100, 100))
        f[f < .2] = 0
        p = rng.normal(size=f.shape)
        mjd = np.array([0, 3, 5, 12, 19, 40])
        a, b = prepare(p, f)
        np.testing.assert_allclose(a, np.clip(p, -4*np.sqrt(f), 4*np.sqrt(f)), atol=1e-6)
        pos, neg = family(a, b, mjd, .5, 49.5, 49.5)
        P, F = per_night(a, b, mjd, .5, 49.5, 49.5, 1)
        score = P.sum(1)/np.sqrt(np.maximum(F.sum(1), 1e-30))
        valid = score[(F>0).sum(1)>=5]
        np.testing.assert_allclose([pos["score"], neg["score"]], [valid.max(), -valid.min()])
        prior = family(a, b, mjd, .5, 49.5, 49.5, sigma=1.6)
        yy, xx = np.ogrid[-30:31, -30:31]
        penalty = (xx**2 + yy**2) * (.5/1.6)**2
        for sign, peak in zip((1, -1), prior):
            expected = np.maximum(sign*score, 0)**2 - penalty
            self.assertAlmostEqual(peak["score"], np.sqrt(expected[(F>0).sum(1)>=5].max()), places=5)
        self.assertIsNone(family(a, b*0, mjd, .5, 49.5, 49.5)[0]["score"])


if __name__ == "__main__":
    unittest.main()
