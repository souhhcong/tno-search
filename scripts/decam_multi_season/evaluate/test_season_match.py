"""Orbits allowed by one season, and the simulated skies of season_match_sim."""
from copy import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import unittest.mock

import numpy as np
from scipy import ndimage

import season_match as M
import season_match_gpu
import season_match_pixels as pixels
import season_match_report as report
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



class MatcherTest(unittest.TestCase):
    """One bright object on real nights, in maps that hold noise only around its path."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.centre = sim.FIELD
        cls.fake = sim.orbits(3, 8)[1][0]
        nights = [sim.NIGHTS_2016, sim.NIGHTS_2017]
        times = np.concatenate([n[:, 0] for n in nights])
        ra, dec = sim.O.integrate_gravity(np.array(cls.fake["r0_au"]), np.array(cls.fake["v0_au_d"]), sim.REF, times,
                                          sim.O.observer_ephemeris(times)[0])
        a, d = np.radians([ra, dec])
        ray = np.column_stack((np.cos(d)*np.cos(a), np.cos(d)*np.sin(a), np.sin(d))) @ sim.O.basis(*cls.centre).T
        cls.path = ray[:, :2]/ray[:, 2:]*sim.O.ARC/M.PIX
        rng, size, half = np.random.default_rng(2), 9600, 300
        y, x = np.mgrid[-half:half, -half:half]
        maps = []
        for year, table in enumerate(nights):
            folder = Path(cls.tmp.name)/str(year)
            f = M.FieldMaps.create(folder, table[:, 0], (size, size))
            for k, (_, phi) in enumerate(table):
                east, north = cls.path[16*year+k]
                c, r = (size-1)/2-east, (size-1)/2+north
                c0, r0 = int(c)//2*2, int(r)//2*2
                noise = ndimage.gaussian_filter(rng.standard_normal((2*half, 2*half)), np.sqrt(M.PSF_VAR/2))
                sn = noise/noise.std() + 2.5*np.exp(-((x+c0-c)**2+(y+r0-r)**2)/(2*M.PSF_VAR))
                f.sn[k, r0-half:r0+half, c0-half:c0+half] = 128+np.rint(np.clip(sn, -4, 4)*f.SN_STEPS)
                f.root[k, (r0-half)//2:(r0+half)//2, (c0-half)//2:(c0+half)//2] = round(np.sqrt(phi)*f.ROOT_STEPS)
            maps.append(f)
        cls.match = M.Matcher(maps, cls.centre)
        cls.normals = rng.standard_normal((5000, 6))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_orbits_follow_the_integrated_path_for_two_years(self):
        r, v = np.array(self.fake["r0_au"]), np.array(self.fake["v0_au_d"])
        ray, z = sim.O.basis(np.degrees(np.arctan2(r[1], r[0])), np.degrees(np.arcsin(r[2]/np.linalg.norm(r)))), np.linalg.norm(r)
        path = self.match.path(self.match.problem(ray, sim.REF), np.r_[0, 0, 1/z, ray @ v/z])
        np.testing.assert_allclose(path, self.path, atol=.3)

    def test_a_peak_of_either_season_finds_the_object_in_the_other(self):
        for season, nights in enumerate(self.match.seasons):
            peak = dict(score=9., dist=self.fake["dist_au"]+2, path=self.path[nights]+[1., -1.])
            found = self.match.follow(season, peak, self.normals)
            there = self.match.seasons[1-season]
            self.assertLess(np.sqrt(np.mean(np.sum((found["path"]-self.path)**2, 1))), 1.5)
            self.assertGreater(found["other"], 7)
            self.assertGreater(found["total"], 11)
            self.assertTrue(M.steady(found["psi"][there], found["phi"][there]))

    @unittest.skipUnless(sys.platform == "darwin", "Metal only")
    def test_the_gpu_agrees_with_the_reference(self):
        rng = np.random.default_rng(6)
        jobs = []
        for i in range(300):
            season, order = i % 2, np.roll(np.arange(16), i % 3)
            nights = self.match.seasons[season]
            shuffled = copy(self.match).reorder([order, np.arange(16)][::-1 if season == 0 else 1])
            jobs.append((shuffled, season, dict(score=rng.uniform(5.5, 9), dist=rng.uniform(135, 175),
                                                path=self.path[nights]+rng.uniform(-120, 120, 2)*(i > 9))))
        gpu = list(season_match_gpu.follow(jobs, self.normals))
        with unittest.mock.patch.object(season_match_gpu, "MOST_BYTES", 2**26):
            split = list(season_match_gpu.follow(jobs, self.normals))
        np.testing.assert_allclose([o["total"] for o in split], [o["total"] for o in gpu], atol=1e-6)
        cpu = [m.follow(season, peak, self.normals) for m, season, peak in jobs]
        for key, most in (("alone", .01), ("total", .04), ("other", .08)):
            apart = np.array([a[key]-b[key] for a, b in zip(gpu, cpu)])
            self.assertLess(abs(apart.mean()), most, key)
            self.assertLess(np.median(abs(apart)), .01, key)
        np.testing.assert_allclose(gpu[0]["path"], cpu[0]["path"], atol=.5)

    def test_shuffled_nights_lose_the_object(self):
        order = np.roll(np.arange(16), 5)
        shuffled = copy(self.match).reorder([np.arange(16), order])
        found = shuffled.follow(0, dict(score=9., dist=self.fake["dist_au"], path=self.path[:16]), self.normals)
        self.assertLess(found["other"], 5)

    def test_field_maps_give_back_the_tile(self):
        rng = np.random.default_rng(4)
        phi = np.repeat(np.repeat(rng.uniform(1, 9, (2, 30, 40)), 2, 1), 2, 2).astype(np.float32)
        phi[:, 10:20, 6:12] = 0
        psi = (rng.uniform(-3.5, 3.5, phi.shape)*np.sqrt(phi)).astype(np.float32)
        cube = SimpleNamespace(psi=SimpleNamespace(block=lambda r, c: psi[:, r, c]), phi=SimpleNamespace(block=lambda r, c: phi[:, r, c]))
        with tempfile.TemporaryDirectory() as tmp:
            maps = M.FieldMaps.create(Path(tmp)/"m", np.arange(2.), (200, 120))
            maps.save(cube, (20, 100, 10, 70), (160, 100))  # the tile starts at column 40, row 20 of the maps
            sn, root = maps.sn[:, 20:80, 40:120], maps.root[:, 10:40, 20:60]
        np.testing.assert_array_equal(sn == 0, phi == 0)
        seen = phi > 0
        np.testing.assert_allclose((sn[seen]-128.)/maps.SN_STEPS, (psi/np.sqrt(np.maximum(phi, 1)))[seen], atol=.02)
        np.testing.assert_allclose(root/maps.ROOT_STEPS, np.sqrt(phi[:, ::2, ::2]), atol=.02)

class ReportTest(unittest.TestCase):
    def test_cutoff_comes_only_from_the_first_shuffles(self):
        rng = np.random.default_rng(3)
        runs = [[list(np.sqrt(64+2*rng.exponential(1.5, 40))) for _ in range(20)] for _ in range(5)]
        cutoff, parts = report.split_noise(runs, [.5]*5, 8.)
        louder = [r[:10]+[[s+1 for s in run] for run in r[10:]] for r in runs]
        same, more = report.split_noise(louder, [.5]*5, 8.)
        self.assertEqual(cutoff, same)
        self.assertGreater(sum(n for n, _ in more), sum(n for n, _ in parts))
        self.assertEqual([a for _, a in parts], [5.]*5)
        self.assertAlmostEqual(cutoff, np.sqrt(64+2*1.5*np.log(80/report.TARGET)), delta=.35)
        with self.assertRaises(ValueError):
            report.split_noise([r[:10] for r in runs], [.5]*5, 8.)

    def test_rows_for_the_results_table(self):
        r = {"field": "c1", "half": "all", "fakes": [0]*8, "seconds": {"sky": 4.}}
        with unittest.mock.patch.object(report.S, "tiles", return_value=[0]*4):
            alone, both = report.result_rows(r, "frozen test", [8., 12.], 4, {"found": 3}, {"found": 5, "result": "fail"})
        self.assertEqual([(x["test"], x["found"], x["fakes"], x["seconds"]) for x in (alone, both)],
                         [("Season matching, C1", 3, 8, 2.), ("Season matching, C1", 5, 8, 6.)])
        self.assertEqual(both["result"], "fail")
        self.assertLessEqual(set(alone) | set(both), set(report.results.COLUMNS))

    def test_no_false_alarm_still_has_an_upper_limit(self):
        rate, limit = report.false_alarms([[(0, 1.)]*10])
        self.assertEqual(rate, 0)
        self.assertAlmostEqual(limit, .369, delta=.02)  # exact Poisson limit, 3.69 events in 10

    def test_false_alarms_in_one_tile_are_less_certain(self):
        even, crowded = (report.false_alarms([part])[1] for part in ([(1, 1.)]*20, [(20, 1.)]+[(0, 1.)]*19))
        self.assertGreater(crowded, even+.5)

    def test_rates_of_two_searches_add(self):
        rate, limit = report.false_alarms([[(1, 5.)]*2, [(0, 5.)]*2])
        self.assertAlmostEqual(rate, .2)
        self.assertGreater(limit, report.false_alarms([[(1, 5.)]*2])[1])

    def test_only_steady_pairs_on_the_true_path_count(self):
        good = dict(total=9., steady=True, miss=1., start=1)
        fakes = [dict(pairs=q) for q in ([good], [good | dict(steady=False)], [good | dict(miss=3.5)], [])]
        self.assertEqual(report.best_pairs(fakes).tolist(), [9., 0., 0., 0.])
        self.assertEqual(report.best_pairs(fakes, (0,)).tolist(), [0.]*4)

    def test_depth_of_known_fakes(self):
        rng = np.random.default_rng(1)
        mag = rng.uniform(23, 26, 20_000)
        self.assertAlmostEqual(report.half_depth(mag, rng.random(20_000) < 1/(1+np.exp((mag-25)/.1))), 25, delta=.03)

    def test_passing_needs_both_rules(self):
        self.assertEqual([report.verdict(*x) for x in ((10, 10, .5), (9, 10, .1), (10, 9, .51))], [True, False, False])


if __name__ == "__main__":
    unittest.main()
