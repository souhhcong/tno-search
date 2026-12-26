"""Catalogue matching on made-up orbits. No downloads or survey inputs."""
import unittest

import numpy as np

from scripts.rubin import known_catalogue as K
from scripts.rubin.rubin_backsearch import Detection

EPOCH = 61000.


def orbits(**changes):
    """Two TNOs in one season, half a degree apart in mean anomaly."""
    cat = dict(name=["right", "wrong"], packed=["a", "b"], H=[6., 6.], epoch=[EPOCH] * 2, M=[10., 10.5], peri=[40., 40.],
               node=[80., 80.], incl=[5., 9.], e=[.1, .05], a=[44., 41.], oppositions=["1"] * 2, arc=["30 days"] * 2,
               last=["20251230"] * 2)
    return {k: np.array(v) for k, v in (cat | changes).items()}


def seen(cat, k, mjd):
    one = {key: v[k:k + 1] for key, v in cat.items()}
    return np.array([K.direction(one, t) for t in mjd]).T


class KnownCatalogue(unittest.TestCase):
    def test_packed_date(self):
        self.assertEqual(K.packed_date("K26CL"), 61395.)  # 2026 December 21

    def test_orbit_closes_and_reaches_perihelion(self):
        cat = orbits(M=[0., 0.])
        period = 2 * np.pi / np.sqrt(K.GM / cat["a"] ** 3)
        start = K.heliocentric(cat, cat["epoch"])
        np.testing.assert_allclose(np.linalg.norm(start, axis=1), cat["a"] * (1 - cat["e"]), rtol=1e-10)
        np.testing.assert_allclose(K.heliocentric(cat, cat["epoch"] + period), start, atol=1e-6)

    def test_match_names_the_object(self):
        cat, mjd = orbits(), np.array([61200., 61205., 61212.])
        best = K.matches(cat, mjd, *seen(cat, 0, mjd))[0]
        self.assertEqual(best["name"], "right")
        self.assertLess(best["offset"], .1)
        self.assertLess(best["drift"], .1)

    def test_joint_orbit_tells_right_from_wrong(self):
        cat, mjd = orbits(), np.array([61200., 61205., 61212.])
        link = [Detection(t, r, d, .14, str(t)) for t, r, d in zip(mjd, *seen(cat, 0, mjd))]
        self.assertLess(K.joint_chi2(cat, "right", link), 6)
        wrong = K.joint_chi2(cat, "wrong", link)
        self.assertTrue(wrong is None or wrong > 1000)


if __name__ == "__main__":
    unittest.main()
