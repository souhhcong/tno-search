"""Tests for moon_controls.py on made-up brightness. No network."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.binaries import moon_controls as mc  # noqa: E402

DAYS = np.arange(54800., 62000., 2.)
VIEWS = tuple((DAYS, np.column_stack([-51-k*np.cos(DAYS/58), 5+k*np.sin(DAYS/58), 0*DAYS])) for k in (1., 0.))
PERIOD = 18.


def measure(dip, seed=0):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(58500, 61000, 500))
    middle = np.arange(55000., 62000., PERIOD)
    distance, phase, late = mc.md.geometry(t, *VIEWS)
    day = mc.orbit_day(t, middle, PERIOD)
    mag = distance+1+2*phase+.012*np.cos(2*np.pi*(t-late-57000)*24/mc.ma.SPIN_HOURS)+dip*mc.in_window(day, 0., PERIOD)+rng.normal(0, .04, len(t))
    return mc.control(t, np.full(len(t), "1"), mag, np.full(len(t), .04), VIEWS, middle, PERIOD)


class Controls(unittest.TestCase):
    def test_a_dip_shows_on_its_own_side_only(self):
        near, far, places = measure(.06)
        self.assertGreater(places, 20)
        self.assertAlmostEqual(near[0], .06, delta=3*near[1])
        self.assertLess(abs(far[0]), 3*far[1])

    def test_no_dip(self):
        ratio = np.array([[side[0]/side[1] for side in measure(0., seed)[:2]] for seed in range(100)])
        self.assertLess(abs(ratio.mean()), .2)
        self.assertTrue(.75 < ratio.std() < 1.15, ratio.std())

    def test_verdict(self):
        self.assertEqual([mc.verdict(*v) for v in ((.002, .01), (.04, .01), (.015, .01), (-.03, .01))], ["clean", "bad", "too weak", "too weak"])


if __name__ == "__main__":
    unittest.main()
