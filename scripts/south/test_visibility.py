"""Links are held against the nights that should show them; .venv/bin/python -B -m unittest scripts.south.test_visibility"""
import types
import unittest

import numpy as np
import pandas as pd

from scripts.common.orbits import integrate_gravity
from scripts.common.rubin_orbit import basis
from scripts.rubin.season_search import unit
from scripts.south import coverage as V
from scripts.south import search as L
from scripts.south import visibility as W


def sky(seen: float, nights: int = 5) -> types.SimpleNamespace:
    d = pd.DataFrame(dict(night=np.arange(nights)))
    return types.SimpleNamespace(d=d, t0=0.0, watch=types.SimpleNamespace(chance=lambda *_: seen))


class Visibility(unittest.TestCase):
    def test_a_body_is_seen_on_most_nights(self):
        due = np.full(15, 2)
        self.assertLess(W.probability(due, np.arange(15) < 4), 0.01)
        self.assertGreater(W.probability(due, np.arange(15) < 9), 0.2)
        self.assertAlmostEqual(W.probability(due, np.ones(15, bool)), 1)
        self.assertEqual(W.probability(np.zeros(0, int), np.zeros(0, bool)), 1)

    def test_sight_lines_match_the_trusted_integrator(self):
        ra, dec, t = 195.0, -40.0, np.linspace(57000, 57700, 15)
        telescope, frame = V.telescope(t)[1], basis(ra, dec)
        start = 60 * unit(np.array([ra]), np.array([dec]))[0]
        speed = frame.T @ np.array([0.0015, -0.001, 0.0005])
        state = np.array([0, 0, *(frame @ speed)[:2] / 60, 1 / 60, (frame @ speed)[2] / 60])
        line = W.sight_lines(state, t - t[7], telescope @ frame.T) @ frame
        exact = unit(*integrate_gravity(start, speed, t[7], t, telescope))
        off = np.degrees(np.linalg.norm(line / np.linalg.norm(line, axis=1)[:, None] - exact, axis=1)) * 3600
        self.assertLess(off.max(), 1.0)

    def test_the_shortest_links_must_be_good_in_all_three(self):
        rows, chi = tuple(range(L.FEWEST)), 3.0
        self.assertTrue(L.believable(sky(0.5), rows, chi, None, 0.0, 0.5))
        self.assertFalse(L.believable(sky(0.05), rows, 11.0, None, 0.0, 0.05))
        self.assertFalse(L.believable(sky(0.005), rows, chi, None, 0.0, 0.9))

    def test_longer_links_only_need_to_be_seen_often_enough(self):
        rows = tuple(range(L.FEWEST + 1))
        self.assertTrue(L.believable(sky(0.05, len(rows)), rows, 11.0, None, 0.0, 0.05))
        self.assertFalse(L.believable(sky(0.005, len(rows)), rows, 1.0, None, 0.0, 0.9))


if __name__ == "__main__":
    unittest.main()
