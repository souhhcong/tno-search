"""The point-source measurement of object_images on a made-up picture."""
import unittest

import numpy as np

from scripts.hsc import object_images as I


def picture(flux: float, x: float, y: float) -> I.Picture:
    q = object.__new__(I.Picture)
    q.seeing, q.zero, q.bits = .8, 31.4, {"CR": 3}
    s = q.seeing / I.PIXEL / 2.355
    yy, xx = np.mgrid[:101, :101]
    q.image = 100 + np.random.default_rng(1).normal(0, 5, (101, 101)) + flux * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 2 / s ** 2) / (2 * np.pi * s ** 2)
    q.variance, q.mask = np.full((101, 101), 25.), np.zeros((101, 101), int)
    return q


class Measure(unittest.TestCase):
    def test_flux_place_and_width_of_a_source(self):
        q = picture(3000, 52.3, 48.1)
        got = q.best_near(50, 50)
        self.assertAlmostEqual(got["mag"], 31.4 - 2.5 * np.log10(3000), delta=.06)
        self.assertLess(np.hypot(got["x"] - 52.3, got["y"] - 48.1), .6)
        self.assertAlmostEqual(q.width(got["x"], got["y"]), 1, delta=.15)

    def test_empty_sky_is_weak(self):
        self.assertLess(picture(0, 50, 50).best_near(50, 50)["sn"], 5)

    def test_reports_a_cosmic_ray(self):
        q = picture(0, 50, 50)
        self.assertEqual(q.blemishes(50, 50), [])
        q.mask[51, 49] = 1 << 3
        self.assertEqual(q.blemishes(50, 50), ["CR"])


if __name__ == "__main__":
    unittest.main()
