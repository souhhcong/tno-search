"""deep_search on a made-up sky: fixed sources on every picture, faint ones on some nights only, and objects that move."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.common.rubin_orbit import basis
from scripts.hsc import deep_search as D
from scripts.planet_x2.ssp_bright import observer_xyz

NIGHTS = {58810.2: "HSC-R", 58815.2: "HSC-G", 58816.2: "HSC-R", 58818.2: "HSC-I", 58819.2: "HSC-I"}
HALF = 0.4      # deg, small so that the sky is as crowded as the real one


def sky(fixed=30000, one_night=1000, seed=1):
    """Five nights of five pictures over an hour, each one square covering the field."""
    rng = np.random.default_rng(seed)
    place = lambda n: (D.CENTRE[0] + rng.uniform(-HALF, HALF, n), D.CENTRE[1] + rng.uniform(-HALF, HALF, n))
    ra, dec = place(fixed)
    corner = np.array([[-HALF, -HALF], [HALF, -HALF], [HALF, HALF], [-HALF, HALF]]) + D.CENTRE
    out = []
    for start, band in NIGHTS.items():
        faint = place(one_night)
        for k in range(5):
            a, d = np.r_[ra, faint[0]], np.r_[dec, faint[1]]
            a, d = a + rng.normal(0, .05 / 3600, len(a)), d + rng.normal(0, .05 / 3600, len(a))
            mjd = start + k * 15 / 1440
            out.append(dict(visit=len(out), mjd=mjd, night=int(mjd), band=band, seeing=.8, xyz=D.unit(a, d), flux=np.full(len(a), 400.),
                            err=np.full(len(a), 30.), good=np.ones(len(a), bool), feet=corner[None], noise=np.array([30.]),
                            observer=observer_xyz(np.array([mjd]))[0][0]))
    return out


class DeepSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vs, cls.frame = sky(), basis(*D.CENTRE)
        with patch.object(D, "FAKE_HALF", .3):
            cls.added, cls.truth = D.make_fakes(cls.vs, cls.frame, 40)
        col = D.stack(cls.vs, cls.added)
        cls.col, cls.keep = col, D.moving(col, cls.vs, cls.added)
        cls.s = D.sightings({k: v[cls.keep] for k, v in col.items()}, cls.frame)
        cls.t0 = min(v["mjd"] for v in cls.vs)
        cls.links = D.link(cls.s, cls.t0)

    def test_fixed_sources_go_and_slow_objects_stay(self):
        kept = np.zeros(len(self.col["fake"]), bool)
        kept[self.keep] = True
        for i in range(len(self.vs)):
            first = np.flatnonzero((self.col["mjd"] == self.vs[i]["mjd"]) & (self.col["fake"] < 0))[:30000]
            self.assertLess(kept[first].mean(), .001)
        self.assertGreater(kept[self.col["fake"] >= 0].mean(), .95)

    def test_finds_objects_at_every_distance(self):
        for name, (able, found) in D.recovered(self.links, self.truth).items():
            if "AU" in name:
                with self.subTest(name):
                    self.assertGreater(able, 10)
                    self.assertGreaterEqual(found / able, .9)

    def test_distance_is_right_when_five_nights_fix_it(self):
        ratio = [x["distance_au"] / self.truth[x["fakes"][0]]["distance"] for x in self.links
                 if x["nights"] == 5 and len(x["fakes"]) == 1 and x["fakes"][0] >= 0 and self.truth[x["fakes"][0]]["distance"] < 100]
        self.assertGreater(len(ratio), 30)
        self.assertLess(abs(np.median(ratio) - 1), .1)

    def test_slid_nights_break_the_objects(self):
        found = D.link(D.slide(self.s, np.random.default_rng(2)), self.t0)
        self.assertLess(sum(x["full"] >= 4 for x in found), 3)

    def test_real_search_is_refused_until_locked(self):
        with patch.object(D, "locked", return_value=False), self.assertRaises(SystemExit):
            D.run("real")

    def test_known_object_is_counted_and_matched_to_its_link(self):
        q = next(x["fakes"][0] for x in self.links if x["nights"] == 5 and self.truth[x["fakes"][0]]["distance"] == 45)
        k = self.col["fake"] == q
        rows = []
        for v in self.vs:
            at = self.col["xyz"][k & (self.col["mjd"] == v["mjd"])]
            if len(at):
                x, y, z = at[0]
                rows.append([v["visit"], np.degrees(np.arctan2(y, x)) % 360, np.degrees(np.arcsin(z))])
        seen = [dict(v, xyz=np.concatenate([v["xyz"], a["xyz"]]), good=np.r_[v["good"], np.ones(len(a["xyz"]), bool)])
                for v, a in zip(self.vs, self.added) if v["visit"] in {r[0] for r in rows}]
        with tempfile.TemporaryDirectory() as home, patch.object(D, "OUT", Path(home)):
            (Path(home) / "known_places.json").write_text(json.dumps({"one": rows}))
            one, = D.known(seen, self.links)
        self.assertEqual(one["nights"], 5)
        self.assertEqual([self.links[n]["fakes"] for n in one["links"]], [[q]])

    def test_lock_needs_every_picture(self):
        with tempfile.TemporaryDirectory() as home, patch.object(D, "OUT", Path(home)), patch.object(D, "PICTURES", 10 ** 6):
            with self.assertRaises(SystemExit):
                D.lock()
            self.assertFalse(D.locked())


if __name__ == "__main__":
    unittest.main()
