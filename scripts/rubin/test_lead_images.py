import unittest

import numpy as np

from scripts.rubin import lead_images as X


def sky(rng, flux, scale=1.0, size=200):
    """Filtered noise plus point sources given as (row, column, counts)."""
    y, x = np.mgrid[:size, :size]
    image = X.gaussian_filter(rng.normal(size=(size, size)), X.SHARP)
    image /= X.mad(image)
    for row, col, counts in flux:
        image += counts * np.exp(-((y - row)**2 + (x - col)**2) / (2 * X.SHARP**2))
    return (image * scale).astype("f4")


class LeadImages(unittest.TestCase):
    def test_other_nights_remove_galaxies_and_keep_a_mover(self):
        rng = np.random.default_rng(1)
        galaxies = [(r, c, 14.0 if r == 20 else 8.0) for r in range(20, 190, 40) for c in range(20, 190, 40)]
        rows = [dict(band="r", date=d) for d in "abc"]
        images = [sky(rng, galaxies + [(100, 80, 8.0)]), sky(rng, galaxies, 3.0), sky(rng, galaxies, 3.0)]
        diff = X.difference(0, rows, [({(0, X.SHARP): i}, 1.4) for i in images])
        self.assertAlmostEqual(diff["ratios"][1], 1 / 3, delta=0.05)
        signal = diff["counts"] / diff["noise"]
        self.assertGreater(signal[100, 80], 4)
        self.assertTrue(np.isnan([signal[r, c] for r, c, counts in galaxies if counts == 14]).all())
        self.assertLess(np.max(np.abs([signal[r, c] for r, c, counts in galaxies if counts == 8])), 4)

    def test_same_night_and_other_bands_are_never_subtracted(self):
        rows = [dict(band="r", date="a"), dict(band="r", date="a"), dict(band="i", date="b")]
        images = [({(0, X.SHARP): sky(np.random.default_rng(i), [])}, 1.4) for i in range(3)]
        self.assertIsNone(X.difference(0, rows, images))

    def test_unusable_pixels_carry_no_weight(self):
        self.assertAlmostEqual(float(X.score(np.array([3.0, 3.0, np.nan]), np.ones(3))), 6 / np.sqrt(2))

    def test_one_exposure_cannot_win_alone(self):
        self.assertAlmostEqual(float(X.score(np.array([50.0, 0, 0, 0]), np.ones(4))), X.CAP / 2)

    def test_zero_points_pass_through_the_flux_ratios_or_use_a_clear_sky(self):
        lone = dict(FILTER="r DECam", EXPTIME=100.0, AVSKY=50.0, SKYSUB=100.0)
        zeros = X.zero_points([{"MAGZERO": 30.0}, {}, {}, lone], [None, dict(ratios={0: 0.1}), dict(ratios={1: 1.0}), None])
        np.testing.assert_allclose(zeros, [30.0, 27.5, 27.5, X.CLEAR_ZERO["r"] + 5 - 2.5 * np.log10(2)])

    def test_the_rule_needs_both_the_score_and_more_than_one_night(self):
        empty = np.tile(np.linspace(0, 5, 2000)[:, None], 2)
        np.testing.assert_array_equal(X.passes([[5.1, 5.0], [5.1, 1.0], [4.9, 5.0]], empty), [True, False, False])


if __name__ == "__main__":
    unittest.main()
