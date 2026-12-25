"""Bodies on exact orbits must come back from the search; .venv/bin/python -B -m unittest scripts.south.test_south"""
import unittest

import numpy as np
import pandas as pd

from scripts.common.orbits import integrate_gravity
from scripts.common.rubin_orbit import site_position
from scripts.rubin.season_search import unit
from scripts.south import coverage as V
from scripts.south import detections as D
from scripts.south import night_test as N
from scripts.south import search as L
from scripts.south import simulation as M
from scripts.south.catalogue import PILOT

PATCH = PILOT[0]
DAYS = np.array([0.10, 0.35, 9.2, 26.3, 380.1, 401.2, 744.2]) + 57500     # the first night has two exposures


def sky(slide: bool = False, days: np.ndarray = DAYS, inward: float = 0) -> L.Sky:
    """Four bodies on bound orbits; `inward` is their speed towards the Sun over the circular speed."""
    rng = np.random.default_rng(1)
    place = [site_position("W84", t) for t in days]
    tdb, xyz = np.array([float(t) for t, _ in place]), np.array([x for _, x in place])
    rows = []
    for body, (distance, dra, ddec) in enumerate(((40, -1.2, .8), (60, 1., 1.), (90, 0, -1.2), (130, 1.2, -.5))):
        start = xyz[0] + distance * unit(np.array([PATCH.ra + dra]), np.array([PATCH.dec + ddec]))[0]
        speed = np.cross(start, [0, 0, 1.])
        speed *= 0.9 * np.sqrt(L.MU / np.linalg.norm(start)) / np.linalg.norm(speed)
        speed -= inward * np.sqrt(L.MU / np.linalg.norm(start)) * start / np.linalg.norm(start)
        ra, dec = integrate_gravity(start, speed, tdb[0], tdb, xyz)
        for i in range(len(days)):
            rows.append(dict(ra=ra[i] + rng.normal(0, M.SCATTER) / 3600 / np.cos(np.radians(dec[i])), dec=dec[i] + rng.normal(0, M.SCATTER) / 3600,
                             tdb=tdb[i], tai=days[i], night=int(np.floor(days[i] - .5)), ox=xyz[i, 0], oy=xyz[i, 1], oz=xyz[i, 2],
                             body=body, mag_auto=21.8, magerr_auto=.1, filter="r"))
    s = L.Sky(pd.DataFrame(rows), PATCH)
    return s.slid(rng) if slide else s


def links(s: L.Sky) -> list[dict]:
    return L.distinct(s, L.links_of(s)[1])


class South(unittest.TestCase):
    def test_every_body_is_linked_whole_at_its_distance(self):
        got = {x["bodies"][0]: x for x in links(sky()) if len(x["bodies"]) == 1}
        self.assertEqual(set(got), {0, 1, 2, 3})
        for body, distance in enumerate((40, 60, 90, 130)):
            self.assertEqual(got[body]["nights"], 6)
            self.assertAlmostEqual(got[body]["distance_au"] / distance, 1, delta=0.05)

    def test_radial_motion_over_188_days_is_followed(self):
        """Nights spaced like those of 2010 FX86, which starts of 60 days without radial motion missed."""
        days = np.array([0.1, 95.2, 188.1, 395.3, 750.2, 1110.2]) + 57500
        got = links(sky(days=days, inward=0.4))
        self.assertEqual([(x["nights"], len(x["bodies"])) for x in got], [(6, 1)] * 4)
        self.assertEqual({x["bodies"][0] for x in got}, {0, 1, 2, 3})

    def test_slid_nights_break_every_link(self):
        self.assertEqual(links(sky(slide=True)), [])

    def test_one_night_keeps_one_row_per_body(self):
        s = sky()
        first = s.d[s.d.night == s.d.night.min()]
        kept = D.one_per_night(first.assign(filter="r"))
        self.assertEqual(sorted(kept.body), [0, 1, 2, 3])
        self.assertTrue((kept.repeats == 2).all())

    def test_a_sky_only_starts_links_where_it_may(self):
        s = sky()
        everywhere = {tuple(x["rows"]) for x in links(s)}
        self.assertTrue(everywhere)
        s.first[:] = False
        self.assertEqual(L.links_of(s)[0], 0)
        s.first[s.night == s.night.min()] = True        # the other nights then have no detection to start from
        self.assertEqual({tuple(x["rows"]) for x in links(s)}, everywhere)

    def test_starts_keep_to_one_brightness(self):
        s = sky()
        count = L.links_of(s)[0]
        s.d.loc[s.night % 2 == 0, "mag_auto"] += 3
        self.assertLess(L.links_of(s)[0], count / 2)

    def test_full_links_take_their_bodys_other_nights(self):
        days = np.concatenate([np.array([0.1, 9.2, 30.3]) + 57000 + 370 * year for year in range(6)])
        got = links(sky(days=days))
        self.assertEqual([(x["nights"], len(x["bodies"])) for x in got], [(18, 1)] * 4)
        self.assertTrue(all(len(x["rows"]) >= L.FULL for x in got))

    def test_verdict_limits(self):
        def failures(links: int, seconds: float = 20.0, found: int = 6) -> list[str]:
            bodies = pd.DataFrame(dict(distance=[40.0] * 10, enough=[True] * found + [False] * (10 - found), linked=[True] * found + [False] * (10 - found)))
            skies = dict(joined=[[5]] * links + [[]] * (N.SKIES - links))
            return [k for k, good in N.verdict(bodies, [dict(links=100, mixed=2)], skies, 64.0, seconds)["passes"].items() if not good]
        self.assertEqual(failures(5), [])
        self.assertEqual(failures(6), ["chance"])
        self.assertEqual(failures(0, seconds=61.0), ["runtime"])
        self.assertEqual(failures(0, found=5), ["reach"])

    def test_cross_season_doublets_without_200d_triplet(self):
        """Bodies with two nights per season and no 200-day triplet are linked by doublets.c."""
        days = np.array([0.1, 10.2, 365.1, 375.2, 730.1, 740.2]) + 57500
        nights = np.floor(days - 0.5).astype(int)
        self.assertFalse(N.enough_nights(nights))
        got = {x["bodies"][0]: x for x in links(sky(days=days, inward=0.3)) if len(x["bodies"]) == 1}
        self.assertEqual(set(got), {0, 1, 2, 3})
        for body, distance in enumerate((40, 60, 90, 130)):
            self.assertEqual(got[body]["nights"], 6)
            self.assertAlmostEqual(got[body]["distance_au"] / distance, 1, delta=0.05)

    def test_enough_nights(self):
        for nights, enough in (([0, 5, 30, 400, 420], True), ([0, 5, 30, 400], False), ([0, 1, 2, 400, 401, 402], False), ([0, 30, 60, 61, 62, 63], True), ([0, 70, 140, 210, 280, 350], True), ([0, 110, 220, 330, 440, 550], False)):
            self.assertEqual(N.enough_nights(np.array(nights)), enough, nights)


if __name__ == "__main__":
    unittest.main()
