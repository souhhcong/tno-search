"""Tests for moon_ptf.py on artificial catalogues. No network."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.binaries import moon_ptf as mp  # noqa: E402


def season(seed, dip=0.):
    """Thirty nights of three frames on two detectors; Makemake spins, drifts and is dimmed on the crossing night."""
    rng = np.random.default_rng(seed)
    n = 90
    ra, dec = rng.uniform(190.7, 191.8, n), rng.uniform(26.7, 27.6, n)
    r, colour = rng.uniform(15.3, 18.2, n), rng.uniform(.2, 1.1, n)
    stars = [dict(raMean=a, decMean=d, rMeanPSFMag=m, gMeanPSFMag=m+c) for a, d, m, c in zip(ra, dec, r+rng.normal(0, .01, n), colour)]
    frames, places = [], []
    for night in range(-14, 16):
        for k in range(3):
            t = mp.CROSSING+night+.23+.03*k
            place = (191.25-.012*night, 27.15)
            light = 17+.012*np.cos(2*np.pi*(t-57000)*24/mp.SPIN_HOURS[1]+1)+dip*(night == 0)
            mag = np.r_[r, light]+rng.normal(0, .1)+.03*np.r_[colour-mp.mc.COLOUR, 0]+rng.normal(0, .02)*np.r_[ra-place[0], 0]+rng.normal(0, .006, n+1)
            flux = 10**(-.4*(mag-27))[:, None]*np.ones(5)
            frames.append(mp.Frame(str(t), t, 8 if night < 8 else 7, np.r_[ra, place[0]], np.r_[dec, place[1]], flux, flux*.004, np.ones(n+1, bool)))
            places.append(place)
    return frames, stars, places


def measure(seed, dip):
    frames, stars, places = season(seed, dip)
    zero, _ = mp.calibrate(frames, stars, places, 3)
    light = np.array([mp.find(f, *p, 3)[0]-zero[k] for k, (f, p) in enumerate(zip(frames, places))])
    mjd = np.array([f.mjd for f in frames])
    return mp.judge(mjd, np.array([f.ccd for f in frames]), light, np.abs(mjd-mp.CROSSING)/40, mjd-57000)


class Palomar(unittest.TestCase):
    def test_a_dip_is_found_and_its_absence_too(self):
        for seed in range(3):
            with self.subTest(seed=seed):
                seen, clear = measure(seed, .035), measure(seed, 0.)
                self.assertAlmostEqual(seen["dip"], .035, delta=4*seen["error"])
                self.assertLess(seen["error"], .008)
                self.assertTrue(seen["verdict"].startswith("PASS"))
                self.assertFalse(clear["verdict"].startswith("PASS"))

    def test_verdict(self):
        self.assertTrue(mp.verdict(.035, .010, [.03, .04, .035]).startswith("PASS"))
        self.assertEqual(mp.verdict(.035, .010, [.08, -.01, .035]), "inconclusive")
        self.assertEqual(mp.verdict(.029, .010, [.03, .03, .03]), "inconclusive")
        self.assertTrue(mp.verdict(.002, .008, [0, 0, 0]).startswith("FAIL"))
        self.assertTrue(mp.verdict(.050, .013, [.05]*3).endswith("too large"))

    def test_a_blended_source_and_a_neighbour_are_refused(self):
        frames, _, places = season(1)
        f = frames[0]
        f.clean[-1] = False
        self.assertIsNone(mp.find(f, *places[0], 3))
        sky = mp.sky_of([dict(raMean=191., decMean=27., rMeanPSFMag=-999, iMeanPSFMag=21.5)])
        self.assertTrue(mp.crowded(sky, 191., 27.+4/3600))
        self.assertFalse(mp.crowded(sky, 191., 27.+8/3600))


if __name__ == "__main__":
    unittest.main()
