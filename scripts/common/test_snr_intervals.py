"""The S/N comparison on simulated images, where the truth is known. No project data."""
import sys
import unittest
from pathlib import Path

import numpy as np
from astropy.wcs import WCS

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

import snr_intervals as si

SIZE, FWHM, SKY = 700, 4.0, 10.0
STARS = np.random.default_rng(7).uniform(30, SIZE - 30, (150, 2))
SNR = np.where(np.arange(150) < 50, 60.0, 20.0)  # the bright ones tie the images together


def sky_solution(pointing_error=0.0):
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix = ("RA---TAN", "DEC--TAN"), (150 + pointing_error / 3600, 2), (SIZE / 2, SIZE / 2)
    w.wcs.cdelt = (-0.25 / 3600, 0.25 / 3600)
    return si.by_wcs(w)


def simulated(seed, pointing_error=0.0, name="image"):
    """Stars of known S/N on white noise."""
    im = np.random.default_rng(seed).normal(0, SKY, (SIZE, SIZE))
    yy, xx = np.mgrid[-10:11, -10:11]
    for (x, y), s in zip(STARS, SNR):
        i, j = int(y), int(x)
        star = np.exp(-((xx - (x - j)) ** 2 + (yy - (y - i)) ** 2) * 4 * np.log(2) / FWHM ** 2)
        im[i - 10:i + 11, j - 10:j + 11] += star * s * SKY / np.sqrt((star ** 2).sum())
    return si.make_image(name, "r", im, 0.25, *sky_solution(pointing_error), fwhm=FWHM)


class TestSnr(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images = [simulated(k, name=str(k)) for k in range(4)]
        cls.places = cls.images[0].to_sky(*STARS[SNR == 20].T)

    def test_stars_have_the_snr_they_were_given(self):
        z, _, _ = si.at_place(self.images[0], *self.places)
        self.assertAlmostEqual(float(np.nanmedian(z)), 20, delta=1)
        self.assertAlmostEqual(si.mad(z), 1, delta=0.35)

    def test_pointing_errors_are_removed(self):
        moved = si.register([self.images[0], simulated(9, pointing_error=2.0)])
        self.assertEqual(len(moved), 2)
        z, _, _ = si.at_place(moved[1], *self.places)
        self.assertGreater(float(np.nanmedian(z)), 18)

    def test_images_of_different_sky_are_dropped(self):
        other = simulated(9, pointing_error=900.0)
        self.assertEqual(len(si.register([self.images[0], other])), 1)

    def test_expected_snr_comes_from_the_other_images(self):
        rows = si.real_sources([self.images[0]], self.images[1], [], self.images[2:])
        found = si.real_bin(rows[(rows[:, 1] > 10) & (rows[:, 1] < 30)], (10, 30))
        self.assertAlmostEqual(found["typical"], 20, delta=1)
        self.assertAlmostEqual(found["std"], 1, delta=0.5)

    def test_white_noise_rarely_reaches_five(self):
        rng = np.random.default_rng(3)
        sources = si.peaks(self.images[1], 10)
        z, near = si.noise_places([self.images[0]], self.images[1], sources, rng, [(0, 0)])
        self.assertAlmostEqual(float(np.diff(np.percentile(z[~near], (15.87, 84.13)))[0] / 2), 1, delta=0.2)
        self.assertLess((z[~near] >= 5).mean(), 1e-3)

    def test_two_images_take_the_weaker_one(self):
        rng = np.random.default_rng(3)
        sources = si.peaks(self.images[2], 10)
        z, near = si.noise_places(self.images[:2], self.images[2], sources, rng, [(0, 0), (6, 6)], separately=True)
        self.assertLess(float(np.percentile(z[~near], 99.9)), 3.5)


class TestRoles(unittest.TestCase):
    def test_other_bands_find_and_confirm_and_the_same_band_gives_the_expected_value(self):
        a, b, c, d = images = [simulated(k, name=str(k)) for k in range(4)]
        c.band = d.band = "z"
        self.assertEqual([i.name for i in (si.roles(images, [a])[0], *si.roles(images, [a])[1], *si.roles(images, [a])[2])], ["2", "3", "1"])


class TestSummary(unittest.TestCase):
    def setUp(self):
        self.noise, self.near = np.array([0.0] * 98 + [6.0, 6.0]), np.array([False] * 99 + [True])
        self.real = np.c_[np.r_[np.full(40, 4.5), [10.0]], np.r_[np.full(40, 4.0), [10.0]], np.zeros(41)]

    def test_places_near_sources_are_counted_apart(self):
        found = si.summary(self.noise, self.near, self.real, 3.5)
        self.assertAlmostEqual(found["chance_at_mark"], 1 / 99)
        self.assertAlmostEqual(found["chance_at_mark_near_sources_too"], 0.02)

    def test_real_sources_just_above_the_mark_give_its_std(self):
        found = si.summary(self.noise, self.near, self.real, 3.5)
        self.assertEqual((found["real_at_mark"]["expected"], found["real_at_mark"]["shift"], found["real_at_mark"]["sources"]), ((3.5, 5.5), 0.5, 40))
        self.assertIsNone(si.summary(self.noise, self.near, self.real, 9.5)["real_at_mark"])  # one source is too few

    def test_a_mark_that_is_also_the_edge_of_a_bin_keeps_its_std(self):
        found = si.summary(self.noise, self.near, self.real, 4.0)
        self.assertEqual((found["real_at_mark"]["sources"], len(found["real"])), (40, 1))

    def test_std_ignores_a_few_wild_values(self):
        values = np.r_[np.random.default_rng(1).normal(0, 2, 10_000), np.full(50, 1e4)]
        self.assertAlmostEqual(si.half_width(values), 2, delta=0.1)


class TestMark(unittest.TestCase):
    def test_one_in_a_hundred_empty_places_may_reach_it(self):
        quiet = np.random.default_rng(1).normal(0, 1, 100_000)  # 1 in 100 reach 2.33
        self.assertEqual(si.mark(quiet), 2.5)
        self.assertLess((quiet >= si.mark(quiet)).mean(), si.CHANCE)

    def test_the_chance_limit_is_that_of_the_detection_standard(self):
        import detection_standard
        self.assertEqual(si.CHANCE, detection_standard.RANDOM_SHARE)

    @unittest.skipUnless(all((si.OUT / f"{n}.json").exists() for n in si.SETS), "the measurements are on the Mac that made them")
    def test_the_grader_uses_the_measured_marks(self):
        from detection_standard import ORBIT_SNR
        measured = {n: m if m <= si.USABLE else float("inf") for n, m in si.marks().items()}
        self.assertEqual(measured.pop("X11 sharp"), ORBIT_SNR["X11"]["image"])
        self.assertEqual(measured.pop("X11 blurred"), ORBIT_SNR["X11"]["image"])
        self.assertEqual(measured, {f"{code} {data}": m for code, kinds in ORBIT_SNR.items() if code not in ("X11", "X05") for data, m in kinds.items()})


class TestDepths(unittest.TestCase):
    def chip(self, name, seconds, band="r", ra=150.0):
        return {"path": name, "band": band, "seconds": seconds, "ra": ra, "dec": 2.0}

    def test_sets_share_place_band_and_depth(self):
        found = [self.chip(f"r{k}", 90) for k in range(3)] + [self.chip("long", 300), self.chip("g", 90, "g"), self.chip("far", 90, ra=151.0)]
        self.assertEqual(si.overlapping(found, 60, 110), [["r0", "r1", "r2"]])

    def test_no_more_than_two_sets_of_one_band_and_exposure_time(self):
        found = [self.chip(f"{ra}-{k}", 90, ra=ra) for ra in (150.0, 151.0, 152.0) for k in range(3)]
        self.assertEqual(len(si.overlapping(found, 60, 110)), 2)

    def test_the_sealed_field_is_not_a_named_deep_field(self):
        import pandas as pd
        places = pd.DataFrame({"ra": [150.1, 9.45, 200.0], "dec": [2.2, -44.0, 0.0]})
        self.assertEqual(si.in_deep_field(places).tolist(), [True, False, False])


if __name__ == "__main__":
    unittest.main()
