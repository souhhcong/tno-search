"""The western area as one sky; .venv/bin/python -B -m unittest scripts.south.test_area"""
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from scripts.common.rubin_orbit import basis
from scripts.rubin.season_search import unit
from scripts.south import area as A
from scripts.south import coverage as V
from scripts.south.test_doublets import separated_sky
from scripts.south.test_south import PATCH, sky
from scripts.south.visibility import Watch

CENTRES = A.west_area().centres


def whole(turn: float) -> pd.DataFrame:
    """The four bodies of test_south, moved in RA so that they lie elsewhere among the centres."""
    d = sky().d.copy()
    away = np.radians(turn)
    d["ra"] = (d.ra + turn) % 360
    d["ox"], d["oy"] = np.cos(away) * d.ox - np.sin(away) * d.oy, np.sin(away) * d.ox + np.cos(away) * d.oy
    return d


class Area(unittest.TestCase):
    def test_tile_union_keeps_lower_edges_and_excludes_upper_edges(self):
        boxes = ((1., 3., 0., 2.), (2., 4., 1., 3.), (5., 6., 0., 1.))
        area = A.Area("fixture", 2., 1., 0., boxes=boxes)
        ra, dec = np.meshgrid(np.arange(0., 7., .5), np.arange(-1., 4., .5))
        expected = np.logical_or.reduce([(ra >= a) & (ra < b) & (dec >= c) & (dec < d)
                                         for a, b, c, d in boxes])
        np.testing.assert_array_equal(area.holds(ra, dec), expected)

    def test_long_starts_are_optional_and_overlap_is_merged(self):
        s = separated_sky()
        s.d["row"] = np.arange(len(s.d))
        self.assertEqual(A.links([s], recover=False), [])
        got = A.links([s, s])
        self.assertEqual(sorted(x["bodies"] for x in got), [[0], [1], [2], [3]])
        self.assertEqual(len({row for link in got for row in link["rows"]}), 20)

    def test_only_the_local_starts_are_left_out(self):
        s = separated_sky()
        s.d["row"] = np.arange(len(s.d))
        with mock.patch.object(A.recovery, "additional_fits", wraps=A.recovery.additional_fits) as fits, \
             mock.patch.object(A.recovery, "combine", wraps=A.recovery.combine) as combine:
            A.links([s], local=False)
            self.assertEqual([c.kwargs.get("mode") for c in fits.call_args_list], ["cross", "sparse"])
            A.links([s])
            self.assertEqual(fits.call_count, 5)
            self.assertEqual(combine.call_count, 2)

    def test_every_detection_may_start_links_on_one_map_only(self):
        rng = np.random.default_rng(2)
        d = whole(0).iloc[np.zeros(5000, int)].assign(ra=rng.uniform(181, 240, 5000), dec=rng.uniform(-49, -31, 5000))
        times = np.zeros(len(d), int)
        for s in A.skies(d, NoWatch(), CENTRES):
            np.add.at(times, s.d.row.values[s.first], 1)
        self.assertEqual((times.min(), times.max()), (1, 1))

    def test_bodies_are_linked_wherever_they_lie(self):
        for ra in (187, 194, 208, 222, 233):
            d = whole(ra - PATCH.ra)
            found = A.links(A.skies(d, NoWatch(), CENTRES))
            self.assertEqual(sorted(x["bodies"][0] for x in found), [0, 1, 2, 3], ra)
            for x in found:
                self.assertEqual(set(d.body.values[x["rows"]]), set(x["bodies"]))

    def test_outlines_match_the_layout(self):
        e = pd.DataFrame(dict(exposure=["a"], ra=[200.0], dec=[-40.0]))
        ccds = V.layout(A.C.JOINED[0])
        chips = A.outlines_of(e, ccds)
        ra, dec = chips.ra.values, chips.dec.values
        good = np.isfinite(ra)
        self.assertGreater(good.sum(), 55)
        on = V.on_layout(ccds, np.full(good.sum(), 200.0), np.full(good.sum(), -40.0), ra[good], dec[good])
        self.assertTrue(on.all())


class NoWatch:
    """Stands in for the visibility check, which needs the downloaded exposures."""

    def centred(self, ra, dec):
        return None


class Centred(unittest.TestCase):
    def test_another_map_expects_the_same_nights(self):
        if not (A.OUT / A.C.JOINED[0].name / "exposures.parquet").is_file():
            self.skipTest("needs the downloaded exposures")
        patch = A.C.JOINED[0]
        watch, got = Watch(patch), []
        for ra, dec in ((patch.ra, patch.dec), (patch.ra + 9, patch.dec - 3)):
            x, y, z = basis(ra, dec) @ unit(np.array([patch.ra]), np.array([patch.dec]))[0]
            at_rest = np.array([x / z, y / z, 0, 0, 1 / (60 * z), 0])       # 60 AU from the Sun
            got.append([n.tolist() for n in watch.centred(ra, dec).due(at_rest, float(np.median(watch.tdb)), 21.0)])
        self.assertGreater(len(got[0][0]), 5)
        self.assertEqual(got[0], got[1])


if __name__ == "__main__":
    unittest.main()
