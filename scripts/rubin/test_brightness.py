import math
import unittest

import numpy as np

from scripts.rubin import survey_link as S
from scripts.rubin.brightness import colour_p


def fluxes(mags_r, bands, colours, err=0.02):
    m = np.array(mags_r) + np.array([colours[b] for b in bands])
    f = 10 ** (-0.4 * (m - 31.4))
    return f, err * f / 1.0857


class ColourP(unittest.TestCase):
    def test_tau_zero_is_survey_link_rule(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            bands = rng.choice(list("griz"), 5)
            f, e = fluxes(rng.normal(23, 0.3, 5), bands, S.COLOUR)
            self.assertAlmostEqual(colour_p(f, e, bands, 0.0), S.brightness_p(f, e, bands), places=10)

    def test_large_tau_approaches_per_band(self):
        # Same chi2 in the limit; a finite tau keeps n - 1 degrees of freedom, per-band drops one per extra band.
        from scipy.stats import chi2
        bands = np.array(list("riirz"))
        f, e = fluxes([23.0, 23.1, 22.8, 23.3, 23.0], bands, S.COLOUR)
        c = chi2.isf(colour_p(f, e, bands, math.inf), 2)
        self.assertAlmostEqual(chi2.isf(colour_p(f, e, bands, 1e4), 4), c, places=3)

    def test_odd_colours_pass_only_with_allowance(self):
        icegiant = dict(g=-0.2, r=0.0, i=1.13, z=2.16)
        bands = np.array(list("rriirz"))
        f, e = fluxes([23.0] * 6, bands, icegiant)
        self.assertLess(colour_p(f, e, bands, 0.0), 1e-3)
        self.assertGreater(colour_p(f, e, bands, math.inf), 0.5)
        self.assertGreater(colour_p(f, e, bands, 2.0), 1e-3)

    def test_variable_within_a_band_fails_for_any_tau(self):
        bands = np.array(list("iiii"))
        f, e = fluxes([22.0, 23.5, 22.0, 23.5], bands, S.COLOUR)
        for tau in (0.0, 1.0, math.inf):
            self.assertLess(colour_p(f, e, bands, tau), 1e-3)

    def test_one_detection_per_band_has_no_test_per_band(self):
        bands = np.array(list("griz"))
        f, e = fluxes([20.0, 23.0, 25.0, 21.0], bands, S.COLOUR)
        self.assertEqual(colour_p(f, e, bands, math.inf), 1.0)


if __name__ == "__main__":
    unittest.main()
