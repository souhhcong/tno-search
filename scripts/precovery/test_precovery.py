import sys
import unittest
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
import track_stack as T
import two_point_orbits as orbits


def noise_maps(rng, mjds):
    """Unit-weight maps of white noise smoothed by the star profile, wide enough for the whole track."""
    y, x = np.mgrid[-12:13, -12:13] * 0.25
    psf = np.exp(-(x**2 + y**2) / 2 / 0.45**2)
    psf /= psf.sum()
    maps = []
    for m in mjds:
        px, py = orbits.predict(orbits.draw(500, np.random.default_rng(0)), np.full(500, m))
        shape = (int((np.ptp(py) + 160) / .5), int((np.ptp(px) + 160) / .5))
        z = T.ndi.gaussian_filter(rng.normal(size=shape), 0.9)
        maps.append(dict(psi=(z / z.std() * 3).astype(np.float32), phi=np.full(shape, 9, np.float32), psf=psf,
                         west=px.min() - 80, south=py.min() - 80, step=0.5, mjd=m, key=str(m)))
    return maps


class Orbits(unittest.TestCase):
    def test_plane_round_trip(self):
        ra, dec = orbits.to_sky(*orbits.to_plane(35.4, -49.3))
        self.assertAlmostEqual(float(ra), 35.4, 9)
        self.assertAlmostEqual(float(dec), -49.3, 9)

    def test_drawn_orbits_pass_both_positions(self):
        orb = orbits.draw(300, np.random.default_rng(1)).T
        inside = np.mean([T.mismatch(o) <= T.CHI2 for o in orb])
        self.assertGreater(inside, 0.97)

    def test_through_hits_its_two_points(self):
        first, second = (np.array([10.]), np.array([20.]), np.array([45545.])), (np.array([-300.]), np.array([900.]), np.array([54095.]))
        orb = orbits.through(np.array([1 / 500]), np.array([1e-3]), first, second)
        for x, y, t in (first, second):
            px, py = orbits.predict(orb, t)
            self.assertAlmostEqual(px[0], x[0], 6)
            self.assertAlmostEqual(py[0], y[0], 6)


class Search(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mjds = np.array([56548., 56570., 56620., 57610., 57668., 57750., 57980., 58040., 58053., 58120., 58440.])
        cls.maps = noise_maps(np.random.default_rng(3), cls.mjds)
        cls.orbit = orbits.draw(1, np.random.default_rng(11))[:, 0]
        jobs = T.grid(0.5, near=.97 / cls.orbit[2], far=1.03 / cls.orbit[2])
        cls.jobs = jobs[np.abs(jobs[:, 1] - cls.orbit[5]) < 4 * T.SLIP * orbits.ARCSEC / cls.orbit[2] / T.HALF_SPAN]

    def test_finds_an_added_object_on_its_track(self):
        stack = T.Stack(T.add_objects(self.maps, [self.orbit], [25.0]))  # 3 sigma per exposure, about 10 in all
        orbit, score = T.search(stack, self.jobs)[0]
        off = T.positions(orbit, self.mjds) - T.positions(self.orbit, self.mjds)
        self.assertGreater(score, 8)
        self.assertLess(np.sqrt((off**2).sum(1).mean()), 1.0)

    def test_displacing_the_exposures_destroys_the_object(self):
        maps = T.add_objects(self.maps, [self.orbit], [25.0])
        stack = T.Stack(maps, T.displacements(self.mjds, np.random.default_rng(5)))
        found = T.search(stack, self.jobs)
        self.assertLess(found[0][1] if found else 0, 8)

    def test_one_exposure_cannot_make_a_peak(self):
        maps = [dict(m) for m in self.maps]
        maps[4]["psi"] = np.full_like(maps[4]["psi"], 1e4)
        self.assertLessEqual(np.abs(T.Stack(maps).nights(self.orbit)[4, 0]), T.CLIP * 3 + 1e-3)

    def test_neighbouring_nights_move_together(self):
        d = T.displacements([100.0, 300.0, 100.01, 101.5], np.random.default_rng(1))
        np.testing.assert_array_equal(d[0], d[2])
        np.testing.assert_array_equal(d[0], d[3])
        self.assertGreater(np.abs(d[0] - d[1]).max(), 0)


if __name__ == "__main__":
    unittest.main()
