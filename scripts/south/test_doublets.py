"""Cross-season doublet seeding and 5-night follow-up selection (CPU only).

    .venv/bin/python -B -m unittest scripts.south.test_doublets
"""
import unittest

import numpy as np
import pandas as pd

from scripts.common.orbits import integrate_gravity
from scripts.common.rubin_orbit import site_position
from scripts.rubin.season_search import unit
from scripts.south import doublets as D2
from scripts.south import pictures as P
from scripts.south import search as L
from scripts.south import simulation as M
from scripts.south.catalogue import PILOT
from scripts.south.leads import DIFFERENT, SAME_OBJECT, UNSETTLED

PATCH = PILOT[0]
# Two nights in each of three seasons: NO three nights fall inside 200 days.
SPLIT_DAYS = np.array([0.1, 10.2, 365.1, 375.2, 730.1, 740.2]) + 57500


def make_sky(days: np.ndarray = SPLIT_DAYS, slide: bool = False, inward: float = 0.3) -> L.Sky:
    rng = np.random.default_rng(7)
    place = [site_position("W84", t) for t in days]
    tdb, xyz = np.array([float(t) for t, _ in place]), np.array([x for _, x in place])
    rows = []
    for body, (distance, dra, ddec) in enumerate(((40, -1.2, 0.8), (60, 1.0, 1.0), (90, 0.0, -1.2), (130, 1.2, -0.5))):
        start = xyz[0] + distance * unit(np.array([PATCH.ra + dra]), np.array([PATCH.dec + ddec]))[0]
        speed = np.cross(start, [0.0, 0.0, 1.0])
        speed *= 0.9 * np.sqrt(L.MU / np.linalg.norm(start)) / np.linalg.norm(speed)
        speed -= inward * np.sqrt(L.MU / np.linalg.norm(start)) * start / np.linalg.norm(start)
        ra, dec = integrate_gravity(start, speed, tdb[0], tdb, xyz)
        for i in range(len(days)):
            rows.append(dict(
                ra=ra[i] + rng.normal(0, M.SCATTER) / 3600 / np.cos(np.radians(dec[i])),
                dec=dec[i] + rng.normal(0, M.SCATTER) / 3600,
                tdb=tdb[i], tai=days[i], night=int(np.floor(days[i] - 0.5)),
                ox=xyz[i, 0], oy=xyz[i, 1], oz=xyz[i, 2],
                body=body, mag_auto=21.8, magerr_auto=0.1, filter="r",
            ))
    s = L.Sky(pd.DataFrame(rows), PATCH)
    return s.slid(rng) if slide else s


def pure_bodies(s: L.Sky, rows: np.ndarray) -> set[int]:
    if not len(rows):
        return set()
    bs = s.d.body.values[rows]
    pure = (bs >= 0).all(axis=1) & (bs == bs[:, :1]).all(axis=1)
    return set(bs[pure, 0].astype(int).tolist())


class Doublets(unittest.TestCase):
    def test_cross_season_quads_all_distances(self):
        s = make_sky()
        rows, states, _, stats = D2.quads(s, near=L.NEAR, far=L.FAR, chance_p=L.CHANCE_P, mag_fn=L.brightness, workers=2)
        self.assertEqual(stats["overflow"], 0)
        self.assertEqual(pure_bodies(s, rows), {0, 1, 2, 3})
        self.assertEqual(states.shape, (len(rows), 6))

    def test_slid_nights_produce_no_quads(self):
        s = make_sky(slide=True)
        rows, _, _, stats = D2.quads(s, near=L.NEAR, far=L.FAR, chance_p=L.CHANCE_P, mag_fn=L.brightness, workers=2)
        self.assertEqual(stats["overflow"], 0)
        self.assertEqual(len(rows), 0)

    def test_first_mask_gates_quads(self):
        s = make_sky()
        s.first[:] = False
        rows, _, _, _ = D2.quads(s, near=L.NEAR, far=L.FAR, chance_p=L.CHANCE_P, mag_fn=L.brightness, workers=2)
        self.assertEqual(len(rows), 0)
        s.first[s.night == s.night.min()] = True
        rows, _, _, _ = D2.quads(s, near=L.NEAR, far=L.FAR, chance_p=L.CHANCE_P, mag_fn=L.brightness, workers=2)
        self.assertEqual(pure_bodies(s, rows), {0, 1, 2, 3})

    def test_brightness_jump_breaks_quads(self):
        s = make_sky()
        every_other = np.unique(s.night)[::2]
        s.d.loc[s.d.night.isin(every_other), "mag_auto"] += 3.0
        rows, _, _, _ = D2.quads(s, near=L.NEAR, far=L.FAR, chance_p=L.CHANCE_P, mag_fn=L.brightness, workers=2)
        self.assertEqual(len(rows), 0)

    def test_has_cross_season_doublets(self):
        self.assertTrue(D2.has_cross_season_doublets(np.array([0, 10, 365, 375]), 40.0))
        self.assertFalse(D2.has_cross_season_doublets(np.array([0, 30, 365, 395]), 40.0))
        self.assertTrue(D2.has_cross_season_doublets(np.array([0, 30, 365, 395]), 60.0))
        self.assertTrue(D2.has_cross_season_doublets(np.array([0, 45, 365, 410]), 90.0))
        self.assertFalse(D2.has_cross_season_doublets(np.array([0, 10, 20, 30]), 90.0))
        self.assertFalse(D2.has_cross_season_doublets(np.array([0, 10, 365]), 90.0))

    def test_followup_candidates(self):
        leads = [
            dict(nights=5, bound=True, known=[], skydex={}, elements=dict(q=35.0, i=12.0)),   # 0: good TNO-like 5n
            dict(nights=5, bound=True, known=[], skydex={}, elements=dict(q=18.0, i=60.0)),   # 1: fails orbit prior
            dict(nights=6, bound=True, known=[], skydex={}, elements=dict(q=40.0, i=5.0)),    # 2: good 6n
            dict(nights=5, bound=False, known=[], skydex={}, elements=dict(q=40.0, i=5.0)),   # 3: unbound
            dict(nights=5, bound=True, known=[dict(name="2010 FX86", offset=3.0, drift=21.0)], skydex={}, elements=dict(q=40.0, i=5.0)),  # 4: known
            dict(nights=5, bound=True, known=[], skydex={"X": 1}, elements=dict(q=40.0, i=5.0)),       # 5: skydex
            dict(nights=4, bound=True, known=[], skydex={}, elements=dict(q=40.0, i=5.0)),    # 6: too few nights
        ]
        self.assertEqual(P.followup_candidates(leads, min_nights=5), [0, 1, 2])
        self.assertEqual(P.followup_candidates(leads, min_nights=5, max_nights=5), [0, 1])
        self.assertEqual(P.followup_candidates(leads, min_nights=5, prior=True), [0, 2])

    def test_only_the_same_object_makes_a_lead_known(self):
        """A similar orbit nearly hid EAST0001."""
        lead = lambda verdict: dict(nights=5, bound=True, known=[], skydex={}, look_alikes=[dict(name="GCT0112", verdict=verdict)])
        self.assertEqual(P.followup_candidates([lead(DIFFERENT), lead(UNSETTLED), lead(SAME_OBJECT)]), [0, 1])
        self.assertEqual(P.why_known(lead(SAME_OBJECT)), "GCT0112 on Skydex")
        self.assertEqual(P.why_known(dict(known=[dict(name="2010 FX86")], skydex={"X": 2})), "2010 FX86 in the MPC's catalogue, X on Skydex, 2 positions on the path")


if __name__ == "__main__":
    unittest.main()
