"""The picture check; .venv/bin/python -B -m unittest scripts.south.test_pictures"""
import unittest

import numpy as np
from astropy.wcs import WCS

from scripts.south import pictures as P


def picture(stars: list[tuple[float, float, float]], noise: float = 10.0) -> P.Picture:
    """A chip with point sources (x, y, flux)."""
    out = object.__new__(P.Picture)
    out.width, out.zero = 1.8, 30.0
    y, x = np.mgrid[:900, :900]
    out.image = np.random.default_rng(1).normal(100, noise, (900, 900))
    for a, b, flux in stars:
        out.image += flux * np.exp(-((x - a) ** 2 + (y - b) ** 2) / 2 / out.width ** 2) / 2 / np.pi / out.width ** 2
    out.mask = np.zeros((900, 900), int)
    out.wcs = WCS(naxis=2)
    out.wcs.wcs.ctype, out.wcs.wcs.crval, out.wcs.wcs.crpix = ["RA---TAN", "DEC--TAN"], [250.0, -35.0], [451, 451]
    out.wcs.wcs.cdelt = [-P.PIXEL / 3600, P.PIXEL / 3600]
    return out


class Pictures(unittest.TestCase):
    def test_a_star_is_measured_at_its_brightness(self):
        m = picture([(450, 450, 3000)]).measure(450, 450)
        self.assertAlmostEqual(m["mag"], 30 - 2.5 * np.log10(3000), delta=.1)
        self.assertGreater(m["snr"], 30)
        self.assertLess(abs(picture([]).measure(450, 450)["snr"]), 4)

    def test_masked_places_are_marked(self):
        p = picture([(450, 450, 3000)])
        p.mask[448:453, 448:453] = 1
        self.assertEqual(p.measure(450, 450)["bad"], 1)

    def test_sources_are_found_where_they_are(self):
        s = P.sources(picture([(450, 450, 3000), (500, 430, 3000)]), 250.0, -35.0, 60)
        s = s[np.argsort(np.hypot(s[:, 0], s[:, 1]))]
        self.assertEqual(len(s), 2)
        np.testing.assert_allclose(s[:, :2], [[0, 0], [-50 * P.PIXEL, -20 * P.PIXEL]], atol=.2)

    def test_a_body_passes_and_field_stars_do_not(self):
        rng = np.random.default_rng(3)
        field = [np.c_[rng.uniform(-120, 120, (60, 2)), np.full(60, 9.0), np.full(60, 21.5)] for _ in range(5)]
        body = [np.r_[s, [[.2, -.1, 9, 21.6]]] for s in field]
        expected, region = np.full(5, 21.5), np.full(5, 1.0)
        self.assertTrue(P.verdict(P.matches(body, expected, region))["confirmed"])
        self.assertFalse(P.verdict(P.matches(field, expected, region))["confirmed"])
        self.assertFalse(P.verdict(P.matches(body, expected + 2, region))["confirmed"])


if __name__ == "__main__":
    unittest.main()
