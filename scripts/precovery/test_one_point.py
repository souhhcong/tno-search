import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
import one_point
import one_point_stack as P
import track_stack
import two_point_orbits as orbits


class OnePoint(unittest.TestCase):
    """A small search on made-up maps: white noise of weight 9, stored the way wide_maps.py stores them."""

    @classmethod
    def setUpClass(cls):
        cls.old_centre, cls.old_data = orbits.CENTRE, P.DATA
        cls.target = one_point.TARGETS["j0250"].use()
        cls.tmp = tempfile.TemporaryDirectory()
        P.DATA = Path(cls.tmp.name)
        home = P.DATA / "j0250"
        (home / "maps").mkdir(parents=True)
        rng = np.random.default_rng(4)
        cls.orbit = np.array(next(o for o in one_point.draw(cls.target, 200, rng).T if P.in_family(cls.target, o) and 450 < 1 / o[2] < 550))
        y, x = np.mgrid[-12:13, -12:13] * 0.25
        psf = np.exp(-(x**2 + y**2) / 2 / 0.45**2)
        rows, psfs = [], {}
        for k, mjd in enumerate([56570., 56620., 56970., 57300., 57350., 57668., 57750., 58040., 58120., 58440.]):
            px, py = orbits.predict(cls.orbit, np.array([mjd]))
            west, south = np.round(px[0] / .5) * .5 - 300, np.round(py[0] / .5) * .5 - 300
            z = track_stack.ndi.gaussian_filter(rng.normal(size=(1200, 1200)), 0.9)
            for name, v in (("snr", np.rint(z / z.std() * 31).astype(np.int8)), ("root", np.full(z.shape, 250, np.uint8))):
                np.save(home / "maps" / f"e{k}_{name}.npy", v)
            rows.append(dict(key=f"e{k}", band="r", mjd=mjd, west=west, south=south, root_step=0.012))
            psfs[f"e{k}"] = psf / psf.sum()
        (home / "maps" / "summary.json").write_text(json.dumps(rows))
        np.savez(home / "psf.npz", **psfs)
        cls.maps = P.Maps(cls.target)
        cls.jobs = P.grid(cls.target, tuple(cls.orbit[3:5] - P.SQUARE / 2), cls.orbit)

    @classmethod
    def tearDownClass(cls):
        orbits.CENTRE, P.DATA = cls.old_centre, cls.old_data
        cls.tmp.cleanup()

    def test_drawn_orbits_are_bound_and_pass_the_position(self):
        orb = one_point.draw(self.target, 300, np.random.default_rng(1)).T
        self.assertGreater(np.mean([P.in_family(self.target, o) for o in orb]), 0.97)

    def test_grid_holds_an_orbit_close_to_any_allowed_one(self):
        """Within the slip limit of the grid, once a constant offset is removed (positions are stepped by half an arcsec)."""
        mjd = np.linspace(56550, 58450, 12)
        sample = one_point.draw(self.target, 400, np.random.default_rng(6)).T
        speed = np.hypot(np.hypot(*sample[:, 3:5].T) * orbits.ARCSEC, sample[:, 5]) / sample[:, 2] / one_point.escape(1 / sample[:, 2])
        for o in np.vstack([sample[:12], sample[speed > 0.97][:8]]):  # the fastest ones sit at the edge of the grid
            jobs = P.grid(self.target, tuple(np.floor(o[3:5] / P.SQUARE) * P.SQUARE), o)
            near = jobs[np.argsort(np.abs(jobs[:, 2:4] - o[3:5]).sum(1))[:4000]]
            t0 = (self.target.mjd - orbits.T_REF) / orbits.YEAR
            at = o[:2] + o[3:5] * t0  # keep the position at the old sighting, then remove the mean offset
            tries = np.column_stack([at - near[:, 2:4] * t0, near[:, 0], near[:, 2:4], near[:, 1]])
            off = [np.subtract(track_stack.positions(q, mjd), track_stack.positions(o, mjd)) for q in tries]
            best = min(np.sqrt(((d - d.mean(0))**2).sum(1).mean()) for d in off)
            self.assertLess(best, 0.75)

    def test_squares_cover_every_drift(self):
        orb = one_point.draw(self.target, 2000, np.random.default_rng(2))
        have = {tuple(c) for c in P.squares()}
        self.assertTrue(all(tuple(np.floor(v / P.SQUARE) * P.SQUARE) in have for v in orb[3:5].T))

    def test_finds_an_added_object(self):
        cut = self.maps.cut(P.sample_of(self.jobs), np.zeros((10, 2)))
        stack = track_stack.Stack(track_stack.add_objects(cut, [self.orbit], [24.6]))
        best = stack.scan(self.jobs)
        k = np.argsort(-best[:, 0])[:200]
        found, scores = stack.refine(np.column_stack([best[k, 1:], self.jobs[k, 0], self.jobs[k, 2:4], self.jobs[k, 1]]))
        off = track_stack.positions(found[scores.argmax()], stack.mjd) - track_stack.positions(self.orbit, stack.mjd)
        self.assertEqual(len(stack.mjd), 10)
        self.assertGreater(scores.max(), 10)
        self.assertLess(np.sqrt((off**2).sum(1).mean()), 1.0)

    def test_orbits_seen_on_too_few_exposures_score_nothing(self):
        cut = track_stack.add_objects(self.maps.cut(P.sample_of(self.jobs), np.zeros((10, 2))), [self.orbit], [23.0])
        for m in cut[4:]:
            m["phi"][:] = 0
        stack, start = track_stack.Stack(cut), self.orbit[None]
        limits = P.limits(self.target)
        for limits.least, want in ((4, True), (5, False)):
            self.assertEqual(stack.refine(start, limits)[1][0] > 7, want)

    def test_refinement_stays_on_bound_orbits_through_the_position(self):
        """A bright object near escape speed and one at the edge of the position: both used to be lost to unbound fits."""
        orb = one_point.draw(self.target, 4000, np.random.default_rng(3)).T
        speed = np.hypot(np.hypot(*orb[:, 3:5].T) * orbits.ARCSEC, orb[:, 5]) / orb[:, 2] / one_point.escape(1 / orb[:, 2])
        miss = np.array([np.hypot(*orbits.predict(o, self.target.mjd))[0] for o in orb])
        reach = P.REACH * P.POSITION_SIGMA
        limits = P.limits(self.target)
        limits.least = 1
        for truth in (orb[speed.argmax()], orb[np.where(miss < reach, miss, 0).argmax()]):
            maps = []
            for k, m in enumerate(self.maps.cut(np.repeat(self.orbit[:, None], 2, 1), np.zeros((10, 2)))):
                x, y = orbits.predict(truth, np.array([m["mjd"]]))
                maps.append(m | dict(west=x[0] - 10.2, south=y[0] - 9.9))
            stack = track_stack.Stack(track_stack.add_objects(maps, [truth], [23.5]))
            found, scores = stack.refine(np.repeat(truth[None], 20, 0), limits)
            self.assertGreater(scores.min(), 10)
            for o in found:
                self.assertLessEqual(np.hypot(np.hypot(*o[3:5]) * orbits.ARCSEC, o[5]) / o[2], one_point.escape(1 / o[2]) * 1.0201)
                self.assertLessEqual(np.hypot(*orbits.predict(o, self.target.mjd))[0], reach * 1.0501)
                self.assertLess(np.sqrt(((track_stack.positions(o, stack.mjd) - track_stack.positions(truth, stack.mjd))**2).sum(1).mean()), 0.5)

    def test_squares_are_all_prepared_in_order(self):
        with mock.patch.multiple(P, LEAST=1, squares=lambda: [(0., 0.), (900., 900.), (40., 0.)]):  # the middle one is empty
            made = [jobs for _, jobs in P.prepared(self.target, self.maps, np.zeros((10, 2)))]
        self.assertEqual([len(j) for j in made], [len(P.grid(self.target, s)) for s in ((0., 0.), (40., 0.))])

    def test_squares_outside_the_images_are_skipped(self):
        far_away = np.full((10, 2), 1e5)
        with mock.patch.object(P, "squares", lambda: [(0., 0.)]):
            self.assertEqual(list(P.prepared(self.target, self.maps, far_away)), [])


if __name__ == "__main__":
    unittest.main()
