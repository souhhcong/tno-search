"""A lead's orbit and its comparison with others; .venv/bin/python -B -m unittest scripts.south.test_leads"""
import unittest

import numpy as np
import pandas as pd

from scripts.south import leads as F
from scripts.south.test_south import sky

DAYS = np.array([57500.1, 57509.2, 57526.3, 57880.1, 57901.2, 58244.2, 58260.3])


class Leads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = sky(days=DAYS).d.sort_values(["body", "tdb"])
        cls.d = d[d.body == 1]
        cls.lead = F.Lead.of(cls.d.iloc[:-1])

    def test_the_orbit_has_the_bodys_distance_and_plane(self):
        e = self.lead.elements()
        self.assertAlmostEqual(e["r"], 60, delta=1.5)
        self.assertTrue(30 < e["q"] < e["a"] < 80)
        self.assertAlmostEqual(e["a"] * (1 - e["e"]), e["q"], places=1)

    def test_a_later_detection_is_on_the_path_and_others_are_not(self):
        x = self.d.iloc[-1]
        seen = np.array([[x.tai, x.ra, x.dec], [x.tai, x.ra + .1, x.dec], [x.tai + 300, x.ra, x.dec]])
        self.assertEqual(self.lead.on_path(seen).tolist(), [0])

    def test_similar_orbits_share_plane_and_size(self):
        mine = dict(a=47.9, i=27.72, node=15.24)
        rows = [("one", "alike", 48.5, 27.8, 15.4, .2), ("one", "other node", 47.9, 27.7, 25.0, .2), ("two", "other size", 60.0, 27.7, 15.2, .2)]
        self.assertEqual(F.similar_orbits(mine, table(rows))["name"].tolist(), ["alike"])

    def look_alike(self, shift: float | None, name: str = "GCT-0112") -> dict:
        """The verdict on an object with the lead's plane and size, posted `shift` degrees of RA from the lead's path."""
        e, d = self.lead.elements(), self.d
        objects = [] if shift is None else [posted_object(name, d.tai.values, d.ra.values + shift, d.dec.values)]
        got = F.look_alikes(self.lead, e, table([("entry", "GCT0112", e["a"], e["i"], e["node"], .13)]), objects)
        self.assertEqual(len(got), 1)
        return got[0]

    def test_a_look_alike_seen_elsewhere_is_another_object(self):
        """GCT0112 has the plane and size of EAST0001 but was 116 degrees away. The old flag read as if they were one."""
        self.assertEqual(self.look_alike(100)["verdict"], F.DIFFERENT)
        self.assertEqual(self.look_alike(.2)["verdict"], F.DIFFERENT)

    def test_a_look_alike_seen_on_the_path_is_the_same_object(self):
        self.assertEqual(self.look_alike(0)["verdict"], F.SAME_OBJECT)

    def test_a_look_alike_without_positions_is_not_settled(self):
        """GCT0229 was the same object as a lead, but its entry gives no positions."""
        self.assertEqual(self.look_alike(None)["verdict"], F.UNSETTLED)
        self.assertEqual(self.look_alike(0, "another name")["verdict"], F.UNSETTLED)


def table(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["entry", "name", "a", "i", "node", "e"])


def posted_object(name: str, mjd: np.ndarray, ra: np.ndarray, dec: np.ndarray) -> F.X.Tracked:
    return F.X.Tracked(frozenset({"entry"}), frozenset({name}), mjd, mjd, ra, dec, np.full(len(mjd), .1), np.zeros((len(mjd), 3)))


if __name__ == "__main__":
    unittest.main()
