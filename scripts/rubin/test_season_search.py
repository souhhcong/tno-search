"""Tests of season_search and its Metal steps (season_gpu)."""
import json
import math
import unittest
from unittest import mock

import numpy as np

from scripts.common.orbits import integrate_gravity
from scripts.common.rubin_orbit import AS, MASSES, basis, project
from scripts.rubin import season_gpu as O
from scripts.rubin import season_search as Q
from scripts.rubin import survey_link as S
from scripts.rubin.night_merge import groups

FIRST, SECOND = (61050, 61053, 61057, 61061, 61066), (61370, 61376, 61381, 61390)
PATCH = dict(index=0, ra=150.3, dec=2.75)


def visits(days):
    v = sorted(json.loads((S.OUT / "visit_stats.json").read_text()).values(), key=lambda v: v["mjd"])
    mjd = np.array([x["mjd"] for x in v])
    return [v[int(np.argmin(abs(mjd - d)))] for d in days]


def path(distance, rng, seen):
    """RA and Dec of a random bound object at the visits, under the pull of the Sun and planets."""
    ray = basis(PATCH["ra"] + rng.uniform(-1, 1), PATCH["dec"] + rng.uniform(-1, 1))[2]
    r0, way = np.array(seen[2]["xyz"]) + distance * ray, rng.normal(size=3)
    v0 = way / np.linalg.norm(way) * math.sqrt(2 * MASSES.sum() / np.linalg.norm(r0)) * .85 * rng.random() ** (1 / 3)
    return integrate_gravity(r0, v0, seen[2]["tdb"], np.array([x["tdb"] for x in seen]), np.array([x["xyz"] for x in seen]))


class TestSeasonSearch(unittest.TestCase):
    def test_repeats_match_night_merge(self):
        rng = np.random.default_rng(1)
        xy, t = rng.uniform(0, 400, (300, 2)), rng.choice(np.linspace(0, .2, 9), 300)
        xy[150:] = xy[:150] + rng.normal(0, .5, (150, 2))
        xyz = np.c_[xy / AS, np.ones(300)]
        a, b = groups(xy, t, Q.RATE_NEAR), Q.repeats(xyz, t)
        self.assertTrue(np.array_equal(a[:, None] == a, b[:, None] == b))
        self.assertLess(len(np.unique(a)), 300)

    def test_asteroids_are_marked_and_slow_objects_kept(self):
        rng, hours = np.random.default_rng(2), np.arange(12) * .1
        def seen(rate, start):
            return np.c_[start + rate * hours, np.zeros(12)] + rng.normal(0, .1, (12, 2))
        xy = np.concatenate([seen(35, 0), seen(5, 1000), rng.uniform(2000, 9000, (12, 2))])
        marked = O.asteroids(np.c_[xy / AS, np.ones(36)], np.tile(hours, 3))
        self.assertGreaterEqual(marked[:12].sum(), 11)
        self.assertEqual(marked[12:].sum(), 0)

    def test_crowded_nights_need_repeats(self):
        self.assertEqual(Q.needed(np.ones(Q.CROWD, int), 100), 1)
        many = np.repeat([1, 2, 3], Q.CROWD)
        self.assertEqual(Q.needed(many, 100), 3)
        self.assertEqual(Q.needed(many, 2 * Q.REPEATS), 2)
        self.assertEqual(Q.needed(many, 1), 1)

    def test_orbit_follows_planets_over_a_year(self):
        rng, seen, frame = np.random.default_rng(3), visits(FIRST + SECOND), basis(PATCH["ra"], PATCH["dec"])
        t, earth = np.array([v["tdb"] for v in seen]) - seen[2]["tdb"], np.array([v["xyz"] for v in seen]) @ frame.T
        for distance in (30, 45, 90, 150, 600):
            xy = project(Q.unit(*path(distance, rng, seen)) @ frame.T)
            start = O.tracks(np.r_[xy[2], 0, 0, 1.03 / distance][None], np.zeros(1), np.array([5]))
            _, _, fit = O.follow(start, O.points(xy[:5], t[:5], earth[:5]), O.points(xy[5:], t[5:], earth[5:]), np.arange(4), 3)
            self.assertEqual(len(fit), 4)
            self.assertLess(O.SEASONS.sigma * math.sqrt(fit["match_chi"].max()), .25)
            # The fit counts from the barycentre, the injected distance from the telescope, 1 AU away.
            self.assertAlmostEqual(1 / fit["state"][0, 4], distance, delta=1.5 + .0001 * distance ** 2)

    def test_cells_find_what_checking_every_detection_finds(self):
        rng, year = np.random.default_rng(4), 365.25
        t = np.sort(np.concatenate([d + rng.uniform(0, 0.3, 400) for d in np.sort(rng.uniform(0, 5 * year, 30))]))
        night = np.floor(t).astype(int)
        earth = lambda t: np.c_[np.cos(2 * np.pi * t / year), np.sin(2 * np.pi * t / year), 0 * t]
        dets = O.points(rng.uniform(-3000, 3000, (len(t), 2)), t, earth(t))
        when = np.sort(rng.uniform(0, 5 * year, (300, 1)) + rng.uniform(0, 150, (300, 3)))
        g = 1 / rng.uniform(35, 150, 300)
        place = rng.uniform(-3000, 3000, (300, 1, 2)) + rng.normal(0, 1, (300, 1, 2)) * when[:, :, None] * 0.3 - g[:, None, None] * earth(when.ravel())[:, :2].reshape(300, 3, 2) * O.AS
        start = O.tracks(np.c_[place.mean(1), np.zeros((300, 2)), g], when.mean(1), np.full(300, 3))
        pts = O.points(place.reshape(-1, 2), when.ravel(), earth(when.ravel()))
        for rule in (O.SEASONS, O.Rule(sigma=0.07, floor=5.0)):
            small = O.reach(start, pts, O.by_night(dets, night), rule)
            with mock.patch.object(O, "CELL", 1e6):       # one cell a night, so every detection is checked
                every = O.reach(start, pts, O.by_night(dets, night), rule)
            self.assertGreater(len(every[1]), 100)
            for a, b in zip(small, every):
                np.testing.assert_array_equal(a, b)
        offset, near = every
        owner = np.repeat(np.arange(300), np.diff(offset))
        own = np.full((300, 1), night[near[0]])
        kept = night[near] != night[near[0]]
        nights = np.array([len(np.unique(night[near[(owner == k) & kept]])) for k in range(300)])
        got = O.reach(start, pts, O.by_night(dets, night), rule, own, 2)
        np.testing.assert_array_equal(got[1], near[kept & (nights[owner] >= 2)])

    def test_joins_an_object_and_not_when_slid(self):
        for name, distance in (("near", 42), ("far", 150), ("far", 500)):
            with self.subTest(distance=distance):
                self.check_join(Q.BANDS[name], distance)

    def check_join(self, band, distance):
        rng, seen = np.random.default_rng(4), visits(FIRST + SECOND)
        ra, dec = path(distance, rng, seen)
        noise = rng.normal(0, .1 / 3600, (2, 9))
        mjd = np.array([v["mjd"] for v in seen])
        col = dict(ra=ra + noise[0], dec=dec + noise[1], midpointMjdTai=mjd, day=np.floor(mjd - .5).astype(int), diaSourceId=np.arange(9) + 100,
                   psfFlux=np.full(9, 1000.), psfFluxErr=np.full(9, 100.), band=np.full(9, "r"), snr=np.full(9, 10.), reliability=np.ones(9),
                   repeats=np.ones(9, int), fake=np.full(9, -1), clear=np.ones(9, bool), tdb=np.array([v["tdb"] for v in seen]), xyz=np.array([v["xyz"] for v in seen]))
        links = Q.run_patch(col, PATCH, "pos", band)["links"]
        self.assertIn([5, 4], [x["nights"] for x in links])
        best = max(links, key=lambda x: sum(x["nights"]))
        self.assertEqual(sorted(map(int, best["ids"])), list(range(100, 109)))
        self.assertAlmostEqual(best["distance_au"] / distance, 1, delta=.05)
        self.assertTrue(Q.strong(best))
        self.assertEqual(Q.run_patch(col, PATCH, "slid", band)["skies"], [[]] * Q.SLIDES)


if __name__ == "__main__":
    unittest.main()
