"""Tests for moon_cfht.py on artificial frames. No network."""

import sys
import unittest
from pathlib import Path

import numpy as np
from astropy.wcs import WCS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.binaries import moon_cfht as mc  # noqa: E402

SHAPE = (1500, 1200)


def pointing(ra, dec):
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = ["RA---TAN", "DEC--TAN"], [ra, dec], [600, 750], [-.187/3600, .187/3600]
    return w


def artificial(name, seed, dip=0., zero=-29.9, seeing=3.2, header=(7., -5.)):
    """A frame of 40 stars and one target of r 17, with the header off by a few pixels."""
    rng = np.random.default_rng(seed)
    wcs, image = pointing(191., 26.7), np.full(SHAPE, 800.)
    yy, xx = np.mgrid[-40:41, -40:41]

    def add(x, y, mag):
        i, j = round(x), round(y)
        profile = (1+((xx-(x-i))**2+(yy-(y-j))**2)/(seeing**2))**-3.
        image[j-40:j+41, i-40:i+41] += 10**(-.4*(mag+zero))*profile/(np.pi*seeing**2/2)
    stars = []
    spots = [(x, y) for x in range(100, 1150, 130) for y in range(100, 1450, 150)]
    rng.shuffle(spots)
    target = spots[0]
    for x, y in spots[1:41]:
        x, y, r, colour = x+rng.uniform(-9, 9), y+rng.uniform(-9, 9), rng.uniform(15.6, 18.3), rng.uniform(.3, 1.)
        ra, dec = wcs.all_pix2world([[x, y]], 0)[0]
        stars.append(dict(raMean=ra, decMean=dec, gMeanPSFMag=r+colour, rMeanPSFMag=r, rMeanKronMag=r, rMeanPSFMagErr=.003, nr=9, ng=9))
        add(x+header[0], y+header[1], r+.02*(colour-mc.COLOUR)+rng.normal(0, .006))
    add(target[0]+header[0], target[1]+header[1], 17+dip)
    return mc.Frame(name, 56809., rng.poisson(image*1.6)/1.6, wcs), stars, target


class Cfht(unittest.TestCase):
    def test_dip_is_measured_through_a_wrong_header(self):
        rest = {}
        parts = [artificial(str(k), k, dip=.03*(k < 3), zero=-29.9+.05*k, seeing=3+.4*k) for k in range(6)]
        table, shifts, shapes = mc.star_table([p[0] for p in parts], {p[0].name: p[1] for p in parts}, mc.APERTURE)
        zero, slope, misses = mc.calibrate(table)
        for frame, _, (x, y) in parts:
            np.testing.assert_allclose(shifts[frame.name], (7, -5), atol=.3)
            rest[frame.name] = mc.brightness(frame.image, x+7, y-5, (mc.APERTURE,), reach=8)[0][0]-zero[frame.name]
        values = np.array(list(rest.values()))
        self.assertAlmostEqual(values[:3].mean()-values[3:].mean(), .03, delta=.006)
        self.assertLess(max(mc.frame_errors(misses).values()), .015)

    def test_a_star_with_a_cosmic_ray_is_dropped(self):
        frame, stars, _ = artificial("a", 4)
        clean = len(mc.star_table([frame], {"a": stars}, mc.APERTURE)[0]["a"])
        x, y = frame.wcs.all_world2pix([[stars[0]["raMean"], stars[0]["decMean"]]], 0)[0]
        frame.image[round(y-5)+7, round(x+7)] += .04*10**(-.4*(stars[0]["rMeanPSFMag"]-29.9))
        self.assertEqual(len(mc.star_table([frame], {"a": stars}, mc.APERTURE)[0]["a"]), clean-1)

    def test_edges_and_saturation_are_refused(self):
        frame, _, (x, y) = artificial("a", 1)
        self.assertIsNone(mc.brightness(frame.image, 20, 700))
        burnt = frame.image.copy()
        burnt[y-5, x+7] = 60000
        self.assertIsNone(mc.brightness(burnt, x+7, y-5))

    def test_neighbours_and_galaxies_are_not_calibration_stars(self):
        star = dict(raMean=191., decMean=26.7, gMeanPSFMag=17.6, rMeanPSFMag=17., rMeanKronMag=17., rMeanPSFMagErr=.003, nr=9, ng=9)
        self.assertEqual(len(mc.good_stars([star])), 1)
        self.assertEqual(len(mc.good_stars([star, dict(star, decMean=26.7+4/3600, rMeanPSFMag=21.)])), 0)
        self.assertEqual(len(mc.good_stars([dict(star, rMeanKronMag=17.07)])), 1)   # usual for real Pan-STARRS stars
        self.assertEqual(len(mc.good_stars([dict(star, rMeanKronMag=16.9)])), 0)

    def test_verdict(self):
        self.assertTrue(mc.verdict(.035, .007, [.03, .035, .04], [0, .002, -.002]).startswith("PASS"))
        self.assertTrue(mc.verdict(.002, .006, [.0, .002, .004], [0, .002, -.002]).startswith("FAIL"))
        self.assertTrue(mc.verdict(.018, .008, [.01, .02, .024], [0, 0, 0]).startswith("inconclusive"))
        self.assertTrue(mc.verdict(.035, .015, [.03, .035, .04], [0, 0, 0]).startswith("inconclusive"))
        self.assertTrue(mc.verdict(.12, .007, [.12, .12, .12], [0, 0, 0]).startswith("inconclusive"))


if __name__ == "__main__":
    unittest.main()
