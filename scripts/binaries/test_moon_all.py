"""Tests for moon_all.py on artificial nights. No network."""

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.binaries import moon_all as ma  # noqa: E402
from scripts.binaries.test_moon_ptf import season as ptf_season  # noqa: E402

DAYS = np.arange(54800., 58100., 2.)
SKY = tuple((DAYS, np.tile(v, (len(DAYS), 1))) for v in ([-51., 5., 0.], [-51., 5., 0.]))   # Makemake standing still, Earth at the Sun
ORBIT = np.array([[18., 23000., np.arctan2(5, -51), 0., 0.]]*7)          # moon's orbit seen edge-on: its pole is not along the sight line
ORBIT[:, 3] = np.pi/2


def season(seed, dip):
    rng = np.random.default_rng(seed)
    mjd = np.sort(np.r_[rng.uniform(56000, 56100, 60), centres(1), centres(-1)])
    front, _ = ma.losses(mjd, ORBIT, SKY)
    survey = np.array(["ptf"]*len(mjd))
    light = 17+.012*np.cos(2*np.pi*(mjd-57000)*24/ma.SPIN_HOURS+1)+dip*front+rng.normal(0, .015, len(mjd))
    return ma.Nights(mjd, survey, np.array(["R"]*len(mjd)), np.array(["8"]*len(mjd)), light, np.full(len(mjd), .005), mjd > 56050), front


def centres(side):
    """Times in 56000-56100 when the moon is deepest in front (1) or behind (-1)."""
    t = np.arange(56000, 56100, .02)
    lost = ma.losses(t, ORBIT, SKY)[0 if side == 1 else 1]
    top = (lost[1:-1] >= lost[:-2]) & (lost[1:-1] > lost[2:]) & (lost[1:-1] > .01)
    return t[1:-1][top][:5]


class AllTelescopes(unittest.TestCase):
    def test_overlap(self):
        np.testing.assert_allclose(ma.overlap([0, 10, 20], 10, 1)[[0, 2]], [.01, 0])
        self.assertTrue(.003 < ma.overlap([10.], 10, 1)[0] < .005)

    def test_front_and_behind_are_half_an_orbit_apart(self):
        front, behind = centres(1), centres(-1)
        self.assertGreater(len(front), 3)
        gap = np.abs(front[:, None]-behind[None]).min(1)
        np.testing.assert_allclose(gap, 9, atol=.1)

    def test_a_dip_is_measured_and_its_absence_too(self):
        for seed in range(3):
            for dip in (0., 1.):
                with self.subTest(seed=seed, dip=dip):
                    nights, _ = season(seed, dip)
                    r = ma.measure(nights, ORBIT, SKY)
                    self.assertAlmostEqual(r["front"], dip, delta=3.5*r["front_error"])
                    self.assertLess(abs(r["behind"]), 3.5*r["behind_error"])
                    self.assertAlmostEqual(r["scatter"]["ptf"], .015, delta=.006)

    def test_only_new_passages_count_in_the_second_number(self):
        nights, front = season(1, 1.)
        light = nights.light.copy()
        light[~nights.new & (front > ma.EVENT)] += 1
        r = ma.measure(ma.replace(nights, light=light), ORBIT, SKY, nights.new)
        self.assertAlmostEqual(r["front"], 1, delta=3.5*r["front_error"])

    def test_noisy_nights_do_not_set_the_scatter(self):
        nights, _ = season(2, 1.)
        noise, light = nights.noise.copy(), nights.light.copy()
        noise[::9], light[::9] = .15, light[::9]+np.random.default_rng(5).normal(0, .15, len(light[::9]))
        r = ma.measure(ma.replace(nights, noise=noise, light=light), ORBIT, SKY)
        self.assertAlmostEqual(r["scatter"]["ptf"], .015, delta=.007)
        self.assertAlmostEqual(r["front"], 1, delta=3.5*r["front_error"])

    def test_frames_without_common_stars_are_calibrated_apart(self):
        frames, stars, places = ptf_season(3)
        few = [k for k, f in enumerate(frames) if f.ccd == 8][:2]
        far = [k for k, f in enumerate(frames) if f.ccd == 8][-3:]
        shifted = [ma.replace(frames[k], mjd=frames[k].mjd+30, ra=frames[k].ra+1.5) for k in far]
        more = [dict(s, raMean=s["raMean"]+1.5) for s in stars]
        found = ma.zero_points([frames[k] for k in few]+shifted, stars+more, [places[k] for k in few]+[(places[k][0]+1.5, places[k][1]) for k in far])
        self.assertEqual(len(found), 5)
        self.assertTrue(all(.012 <= e < .02 for _, e in found.values()))

    def test_verdict(self):
        made = lambda front, behind=0.: dict(front=front, front_error=.2, behind=behind, behind_error=.2)
        low = [(k, 2.) for k in range(ma.LEAST_WRONG)]
        self.assertEqual(ma.verdict(made(1.), made(.9), low), "PASS")
        self.assertEqual(ma.verdict(made(1.), made(.9), [*low, (3, 5.5)]), "inconclusive")
        self.assertEqual(ma.verdict(made(1., .5), made(.9), low), "inconclusive")
        self.assertEqual(ma.verdict(made(.7), made(.9), low), "inconclusive")
        self.assertEqual(ma.verdict(made(1.), made(.1), low), "FAIL")
        with self.assertRaises(ValueError):
            ma.verdict(made(1.), made(.9), low[1:])

    def test_times_outside_the_distance_table_are_refused(self):
        with self.assertRaises(ValueError):
            ma.me.at_times(SKY[0], np.array([DAYS[-1]+1]))

    def test_calibration_never_looks_at_makemake(self):
        frames, stars, places = ptf_season(3)
        asked = []
        find = ma.mp.find
        with mock.patch.object(ma.mp, "load", side_effect=frames), mock.patch.object(ma.mc, "good_stars", return_value=stars), \
                mock.patch.object(ma.mp, "sky_of", return_value=None), mock.patch.object(ma.mp, "makemake_at", return_value=tuple(zip(*places))), \
                mock.patch.object(ma.mp, "find", side_effect=lambda f, ra, dec, *more: asked.append((ra, dec)) or find(f, ra, dec, *more)):
            folder = mock.Mock(glob=lambda _: frames)
            zero = ma.calibrated_frames(folder, mock.Mock(read_text=lambda: "[]"))[2]
        self.assertGreater(len(zero), 0)
        self.assertEqual(set(asked) & set(places), set())


if __name__ == "__main__":
    unittest.main()
