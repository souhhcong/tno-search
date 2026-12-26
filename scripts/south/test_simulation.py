"""The simulated bodies must be what simulation.py promises; .venv/bin/python -B -m unittest scripts.south.test_simulation"""
import math
import unittest

import numpy as np
import pandas as pd

from scripts.common.orbits import integrate_gravity
from scripts.common.rubin_orbit import MASSES
from scripts.rubin.season_search import unit
from scripts.south import coverage as V
from scripts.south import simulation as M
from scripts.south.catalogue import SPARSE

PATCH = SPARSE[2]
HAS_DATA = M.ORBITS.is_file() and (M.OUT / "west_exposures.parquet").is_file() and (M.OUT / PATCH.name / "stars.parquet").is_file()
SQUARES = np.array([[[x, y], [x + .3, y], [x + .3, y + .15], [x, y + .15]] for x, y in ((-.3, 0), (.5, .5))])


class Simulation(unittest.TestCase):
    def test_chip_index_agrees_with_all_edge_tests_across_ra_zero(self):
        # Reversed windings, overlapping outlines, edges, the seam and the antipode.
        boxes = np.concatenate([SQUARES, SQUARES[:1, ::-1] + [.1, 0.]])
        boxes[:, :, 0] %= 360.
        rng = np.random.default_rng(10)
        ra = np.r_[rng.uniform(-1., 1., 400) % 360, boxes[:, :, 0].ravel(), 180.]
        dec = np.r_[rng.uniform(-.1, .8, 400), boxes[:, :, 1].ravel(), .1]
        expected = np.zeros(len(ra), bool)
        for c in boxes:
            x = ((c[:, 0, None] - ra + 180) % 360 - 180) * np.cos(np.radians(c[:, 1].mean()))
            y = c[:, 1, None] - dec
            turn = x * np.roll(y, -1, 0) - y * np.roll(x, -1, 0)
            expected |= (turn > 0).all(0) | (turn < 0).all(0)
        np.testing.assert_array_equal(V.in_outlines(boxes, ra, dec), expected)
        np.testing.assert_array_equal(V.in_outlines(boxes, ra[:12], dec[:12]), expected[:12])

    def test_dwarf_planets_are_large_enough_and_bright_enough(self):
        rng = np.random.default_rng(1)
        for distance, faintest_h in ((40, 5.0), (60, 4.8), (90, 3.0), (130, 1.4)):
            h, v = np.array([M.brightness(distance, distance - 1, rng) for _ in range(2000)]).T
            self.assertLessEqual(v.max(), M.FAINTEST + 1e-9)
            self.assertGreaterEqual(h.min(), M.LEAST_H - 1e-9)
            self.assertAlmostEqual(h.max(), faintest_h, delta=0.05)
            np.testing.assert_allclose(v - h, 5 * math.log10(distance * (distance - 1)))

    def test_small_bodies_outnumber_large_ones_by_the_slope(self):
        rng = np.random.default_rng(2)
        h = np.array([M.brightness(40, 39, rng)[0] for _ in range(20000)])
        self.assertAlmostEqual(np.log10((h < 5).sum() / (h < 4).sum()), M.H_SLOPE, delta=0.03)

    def test_motion_keeps_the_known_bodys_speed_radial_share_and_inclination(self):
        start = 90 * unit(np.array([195.0]), np.array([-40.0]))[0]
        for inclination in (45.0, 135.0):
            known = pd.DataFrame(dict(distance=[90.0, 90.0], speed=0.6, radial=0.3, inclination=[inclination, 176.0]))
            for seed in range(8):
                w = M.velocity(start, known, np.random.default_rng(seed))
                speed, turn = np.linalg.norm(w), np.cross(start, w)
                self.assertAlmostEqual(speed / math.sqrt(2 * MASSES.sum() / 90), 0.6)
                self.assertAlmostEqual(abs(w @ start) / speed / 90, 0.3)
                self.assertAlmostEqual(math.degrees(math.acos(turn @ M.POLE / np.linalg.norm(turn))), inclination)

    def test_orbits_match_the_trusted_integrator(self):
        known = pd.DataFrame(dict(distance=[40.0, 130.0], speed=[0.75, 0.6], radial=[0.5, 0.2], inclination=[50.0, 50.0]))
        rng, t = np.random.default_rng(4), np.linspace(56250, 58780, 60)
        telescope = V.telescope(t)[1]
        start = np.array([40.0, 130.0])[:, None] * unit(np.array([195.0, 195.0]), np.array([-40.0, -40.0]))
        speed, ref = np.array([M.velocity(x, known, rng) for x in start]), np.array([56300.3, 58500.7])
        orbit = M.orbits(start, speed, ref, t[0], t[-1])
        for body in (0, 1):
            line = M.seen_from(orbit, np.full(len(t), body), t, telescope)
            exact = unit(*integrate_gravity(start[body], speed[body], ref[body], t, telescope))
            off = np.linalg.norm(line / np.linalg.norm(line, axis=1)[:, None] - exact, axis=1)
            self.assertLess(np.degrees(off.max()) * 3600, 1e-3)

    def test_layout_covers_its_ccds_and_not_the_gaps(self):
        ra0, dec0 = 200.0, -40.0
        east = np.array([-.15, .1, .65, 0]) / math.cos(math.radians(dec0))
        north = np.array([.07, .07, .57, -.3])
        self.assertEqual(V.on_layout(SQUARES, ra0, dec0, ra0 + east, dec0 + north).tolist(), [True, False, True, False])

    def test_only_sparse_well_covered_sky_is_searched(self):
        c = V.cells()
        self.assertEqual((len(c), int(c.searched.sum())), (905, 326))
        self.assertEqual(V.searched_area(), 326)
        self.assertTrue((c.expected[c.searched == 1] >= 0.5).all())
        np.testing.assert_array_equal(V.searched(c.ra.values, c.dec.values), c.searched == 1)
        self.assertFalse(V.searched(np.array([150.0]), np.array([-40.0]))[0])

    @unittest.skipUnless(HAS_DATA, "needs data/south_dwarf and the MPC orbits")
    def test_known_bodies_give_bound_orbits(self):
        known = M.known_motions()
        self.assertGreater(len(known), 5000)
        self.assertTrue(((known.speed > 0) & (known.speed < 1) & (known.radial >= 0) & (known.radial < 1) & (known.distance > M.BEYOND)).all())

    @unittest.skipUnless(HAS_DATA, "needs data/south_dwarf and the MPC orbits")
    def test_layout_agrees_with_the_catalogues_outlines(self):
        rng, (r0, r1, d0, d1) = np.random.default_rng(1), PATCH.box()
        chips = pd.read_parquet(M.OUT / PATCH.name / "chips.parquet")
        same = covered = 0
        for e in V.exposures(PATCH).sample(60, random_state=1).itertuples():
            ra, dec = rng.uniform(r0, r1, 300), rng.uniform(d0, d1, 300)
            a, b = V.on_chips(chips[chips.exposure == e.exposure], ra, dec), V.on_layout(V.layout(PATCH), e.ra, e.dec, ra, dec)
            same, covered = same + (a & b).sum(), covered + (a | b).sum()
        self.assertGreater(same / covered, 0.98)

    @unittest.skipUnless(HAS_DATA, "needs data/south_dwarf and the MPC orbits")
    def test_bodies_miss_whole_nights_and_leave_the_patch(self):
        rows, bodies = M.simulate(PATCH, 3)
        self.assertEqual(len(bodies), M.BODIES * len(M.DISTANCES))
        self.assertTrue((bodies.h <= M.MOST_H).all() and (bodies.v <= M.FAINTEST).all())
        outside = ~PATCH.holds(rows.ra.values, rows.dec.values)
        self.assertGreater(outside.mean(), 0.05)
        self.assertTrue(V.searched(rows.ra.values[outside], rows.dec.values[outside]).mean() > 0.99)
        self.assertLess(V.apart(rows.ra, rows.dec, PATCH.ra, PATCH.dec).max(), V.REACH + V.FIELD)


if __name__ == "__main__":
    unittest.main()
