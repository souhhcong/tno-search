"""Tests for moon_orbit.py, on artificial orbits. No network."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.binaries import moon_dip, moon_events  # noqa: E402
from scripts.binaries import moon_orbit as mo  # noqa: E402

DAYS = np.array([-322., -315., -309., -305., -241., 7., 16., 2537., 2547., 2607., 2634.])
NAMES = tuple(f"early{k}" for k in range(7))+mo.LATE


def artificial(q, seed=0, error_mas=6.):
    """Positions of a known orbit, with Makemake moving 1.2 degrees a year as the real one does."""
    ra = np.radians(196+.8*DAYS/365.25)
    dec = np.radians(24-.5*DAYS/365.25)
    axes = np.array([mo.sky_axes(a, d) for a, d in zip(np.degrees(ra), np.degrees(dec))])
    scale = np.full(len(DAYS), 52*mo.AU*mo.MAS)
    km = np.einsum("nij,nj->ni", axes, mo.track(q, DAYS))+np.random.default_rng(seed).normal(size=(len(DAYS), 2))*error_mas*scale[:, None]
    return mo.Positions(NAMES, DAYS, axes, km, error_mas*scale, scale)


class MoonOrbit(unittest.TestCase):
    def test_finds_a_circular_orbit_and_its_tilt(self):
        for seed, (ra, dec) in enumerate(((4.8, -.2), (1.9, .3))):
            true = [18.04, 23000., ra, dec, 1., 0, 0]
            found = mo.circular_search(artificial(true, seed), (15., 22.))
            self.assertAlmostEqual(found[0][1][0], 18.04, delta=.002)
            self.assertAlmostEqual(found[0][1][1], 23000, delta=400)
            self.assertGreater(mo.pole_vector(*found[0][1][2:4])@mo.pole_vector(ra, dec), .999)
            self.assertGreater(found[1][0]-found[0][0], 25)

    def test_finds_an_eccentric_orbit(self):
        true = [26.3, 28000., 4.7, -.3, 2., .25, .15]
        _, found = mo.eccentric_search(artificial(true, 3), (22., 31.))
        q = found[0][1]
        self.assertAlmostEqual(q[0], 26.3, delta=.01)
        self.assertAlmostEqual(np.hypot(q[5], q[6]), np.hypot(.25, .15), delta=.03)

    def test_track_is_a_kepler_orbit(self):
        q = [18., 20000., 1., .4, 0., .3, 0.]
        r = np.linalg.norm(mo.track(q, np.linspace(0, 18, 2001)), axis=1)
        self.assertAlmostEqual(r.min(), 14000, delta=1)
        self.assertAlmostEqual(r.max(), 26000, delta=1)
        self.assertLess(np.abs(mo.track(q, np.linspace(0, 18, 50))@mo.pole_vector(1., .4)).max(), 1e-6)

    def test_mass_and_density(self):
        moon = [27.3217, 384748., 0, 0, 0, 0, 0]
        self.assertAlmostEqual(mo.mass(moon)/6.046e24, 1, delta=.01)   # Earth and Moon together
        self.assertAlmostEqual(mo.density(5.972e24, 6371), 5.51, delta=.01)

    def test_closest_is_the_smallest_projected_separation(self):
        q = [18., 23000., 1., .4, 0., 0, 0]
        axes = mo.sky_axes(200., 20.)
        apart = np.linalg.norm(mo.track(q, np.linspace(0, 18, 20001))@axes.T, axis=1)
        self.assertAlmostEqual(apart.min(), mo.closest(q, np.cross(*axes)[None])[0], delta=5)

    def test_passages_are_in_front_and_nearest(self):
        days = np.arange(55000., 55400., 2)
        still = (days, np.tile(52*mo.pole_vector(3.4, .4), (len(days), 1)))
        q = np.array([18., 23000., 4.8, -.2, 1., 0, 0])
        when, apart, _, _ = moon_events.passages(q, still, still)
        sight = mo.pole_vector(3.4, .4)
        for t, a in zip(when, apart):
            near = mo.track(q, t+np.linspace(-.5, .5, 2001)-52/mo.LIGHT-mo.REFERENCE)
            across = np.linalg.norm(near-np.outer(near@sight, sight), axis=1)
            self.assertAlmostEqual(across.min(), a, delta=2)
            self.assertAlmostEqual(np.linspace(-.5, .5, 2001)[across.argmin()], 0, delta=.002)
            self.assertLess(near[1000]@sight, 0)

    def test_dip_is_recovered_through_the_spin(self):
        rng = np.random.default_rng(5)
        t = np.sort(rng.uniform(0, 1500, 120))
        band = np.where(np.arange(120) % 3 == 0, "i", "gaia")
        dip = (band == "i") & (np.arange(120) > 100)
        mag = 17+.3*(band == "i")+.014*np.sin(2*np.pi*t*24/11.413)+.04*dip+rng.normal(0, .004, 120)
        hours, _, fainter = moon_dip.spin_fit(t, band, mag, np.full(120, .004), rng.uniform(0, .02, 120), ~dip, 1, moon_dip.SPIN[1])
        self.assertAlmostEqual(hours, 11.413, delta=.0005)
        self.assertAlmostEqual(fainter[dip].mean(), .04, delta=.005)


if __name__ == "__main__":
    unittest.main()
