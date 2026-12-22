"""Orbits allowed by one season, and the simulated skies of season_match_sim."""
import unittest

import numpy as np

import season_match as M
import season_match_pixels as pixels
import season_match_sim as sim

PHI = np.r_[sim.NIGHTS_2016[:, 1], sim.NIGHTS_2017[:, 1]]
SILENT = np.zeros((sim.SIZE, sim.SIZE), np.float32)


class SeasonMatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.known = sim.orbits(20, 5)
        cls.fake, cls.orbit = cls.known[0]
        cls.rng = np.random.default_rng(3)
        cls.normals = cls.rng.standard_normal((20_000, 6))
        cls.noise = sim.noise_map(cls.rng)

    def test_derivatives_predict_the_other_season(self):
        times = np.r_[sim.NIGHTS_2016[:, 0], sim.NIGHTS_2017[:, 0]]
        seen = sim.O.observer_ephemeris(times)[0]
        o = self.orbit
        ray = o.r0/np.linalg.norm(o.r0)
        frame = sim.O.basis(np.degrees(np.arctan2(ray[1], ray[0])), np.degrees(np.arcsin(ray[2])))
        step = np.array([2e-3, -1e-3, .5, 2e-6, 1e-6, 1e-4])
        r, v = (np.array([a, a+b @ frame]) for a, b in ((o.r0, step[:3]), (o.v0, step[3:])))
        xy = M.positions(r, v, sim.REF, times, seen, frame)
        moved = xy[1]-xy[0]
        self.assertGreater(np.abs(moved).max(), 5)
        np.testing.assert_allclose(o.J @ step, moved, atol=.02*np.abs(moved).max())

    def test_allowed_orbits_are_bound_and_reach_the_truth(self):
        T = self.orbit.transform(PHI, 0, 6.)
        step = M.cloud(T, self.orbit.box, self.normals) @ T.T
        v = np.linalg.norm(self.orbit.v0)
        self.assertLess(v, np.sqrt(2*M.SUN_AND_PLANETS/np.linalg.norm(self.orbit.r0)))
        self.assertTrue((step[:, 5] >= self.orbit.box[1, 0]).all() and (step[:, 5] <= self.orbit.box[1, 1]).all())
        near = np.sqrt(np.mean(np.sum((self.orbit.J[:16] @ step.T)**2, 1), 0))
        far = np.sqrt(np.mean(np.sum((self.orbit.J[16:] @ step.T)**2, 1), 0))
        self.assertLess(np.median(near), 5)
        self.assertGreater(np.median(far), 5*np.median(near))

    def test_source_without_noise_is_followed_to_its_full_score(self):
        for season in (0, 1):
            patch = sim.Patch(SILENT, self.orbit, PHI, self.rng)
            patch.arrays["amplitude"][:] = .55*np.sqrt(PHI)
            score, start, blind = sim.season_peak(patch, self.orbit, season)
            nights = slice(*sim.SEASONS[season])
            self.assertAlmostEqual(score, .55*np.sqrt(PHI[nights].sum()), delta=.01)
            self.assertTrue(blind)
            pair = sim.follow(patch, self.orbit, season, start, score, self.normals, 40)
            self.assertGreater(pair["total"], .98*.55*np.sqrt(PHI.sum()))
            self.assertLess(np.abs(pair["path"]).max(), 2)

    def test_noise_peak_has_its_drawn_score_and_is_a_maximum(self):
        for season in (0, 1):
            patch = sim.Patch(self.noise, self.orbit, PHI, self.rng)
            level, start, _ = sim.season_peak(patch, self.orbit, season)
            nights = slice(*sim.SEASONS[season])
            patch.arrays["amplitude"][nights] = (6-level)*np.sqrt(PHI[nights]/PHI[nights].sum())
            patch.arrays["source"][:] = self.orbit.J @ start
            T = self.orbit.transform(PHI, season, 6.)
            patch.use(T)
            u = np.linalg.solve(T, start)
            self.assertAlmostEqual(patch.score(u, sim.SEASONS[season]), 6, delta=.03)
            top, _ = patch.climb(u, sim.SEASONS[season], self.orbit.season_steps(PHI, season, T))
            self.assertLess(top, 6.1)

    def test_simulated_noise_has_unit_scatter(self):
        patch = sim.Patch(self.noise, self.orbit, PHI, self.rng)
        values = []
        for _ in range(4000):
            patch.arrays["offset"][:] = self.rng.uniform(0, sim.SIZE, (32, 2))
            values.append(patch.score(np.zeros(6)))
        self.assertAlmostEqual(np.std(values), 1, delta=.06)
        self.assertAlmostEqual(np.mean(values), 0, delta=.06)

    def test_source_in_maps_of_real_form(self):
        season = pixels.Season.__new__(pixels.Season)
        season.slots, season.side = list(range(16)), 400
        season.no_data = np.zeros((400, 400, 2), np.float32)
        maps = np.zeros((16, 400, 400, 2), np.float32)
        maps[..., 1] = PHI[16:, None, None]
        maps[3] = 0  # a night without data
        patch = sim.Patch(SILENT, self.orbit, PHI, self.rng)
        pixels.put_real(patch, season, maps, np.arange(16), (200., 200.))
        flux = .55
        patch.arrays["amplitude"][:] = np.r_[flux*np.sqrt(PHI[:16]), np.full(16, flux)]
        score, start, _ = sim.season_peak(patch, self.orbit, 0)
        pair = sim.follow(patch, self.orbit, 0, start, score, self.normals, 40)
        seen = np.delete(PHI, 19)
        self.assertGreater(pair["total"], .98*flux*np.sqrt(seen.sum()))
        self.assertLessEqual(pair["total"], 1.001*flux*np.sqrt(seen.sum()))
        self.assertEqual(pair["nights"][1][19], 0)
        self.assertEqual(pixels.pair_scores(pair), (pair["total"], True))

    def test_checks_reject_uneven_nights(self):
        phi = np.full(16, 10.)
        self.assertTrue(pixels.steady(.5*phi, phi))
        one = np.zeros(16)
        one[4] = 4*np.sqrt(10)
        self.assertFalse(pixels.steady(one, phi))
        phi[4:] = 0
        self.assertFalse(pixels.steady(.5*phi, phi))

    def test_cutoff_and_depth(self):
        self.assertEqual(sim.cutoff(np.arange(100.), 2), 89.)
        self.assertEqual(sim.cutoff(np.arange(5.), 2), 0.)
        mags = self.rng.uniform(24.6, 26.6, 20_000)
        found = self.rng.random(len(mags)) < 1/(1+np.exp((mags-25.7)/.15))
        self.assertAlmostEqual(sim.depth(mags, found), 25.7, delta=.03)


if __name__ == "__main__":
    unittest.main()
