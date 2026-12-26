"""The sparse southern fields; .venv/bin/python -B -m unittest scripts.south.test_sparse_south"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from scripts.south import area as A
from scripts.south import coverage as V
from scripts.south import east as E
from scripts.south import sparse_south as S

E2 = 9.5, -44.0         # the sealed field


class SparseSouth(unittest.TestCase):
    def setUp(self):
        self.t = S.tiles()

    def test_tiles_have_their_own_files_and_do_not_overlap(self):
        t = self.t
        self.assertFalse(t.path.duplicated().any())
        for _, row in t.sort_values("ra0").groupby("dec0"):
            self.assertTrue((row.ra0.values[1:] >= row.ra1.values[:-1] - 2e-6).all())
        self.assertTrue(np.allclose(t.dec1 - t.dec0, 1))

    def test_the_sealed_field_is_far_away(self):
        for ra in (self.t.ra0, self.t.ra, self.t.ra1):
            for dec in (self.t.dec0, self.t.dec1):
                self.assertGreater(V.apart(ra.values, dec.values, *E2).min(), 15)

    def test_each_field_is_its_own_tiles(self):
        for field, count in dict(ra80=708, west_fields=937).items():
            t, area = S.tiles_of(field), A.sparse_area(field)
            self.assertEqual(len(area.boxes), count)
            self.assertTrue(area.holds(t.ra.values, t.dec.values).all())
            others = self.t.drop(t.index)
            self.assertFalse(area.holds(others.ra.values, others.dec.values).any())

    def test_every_tile_is_well_inside_one_plane(self):
        for field, f in S.FIELDS.items():
            t = S.tiles_of(field)
            away = np.min([V.apart(t.ra.values, t.dec.values, *c) for c in f.centres], axis=0)
            self.assertLess(away.max(), 21, field)

    def test_centres_lie_outside_the_searched_areas(self):
        for area in (A.west_area(), A.east_area(), A.plane_area("both")):
            self.assertFalse(area.holds(self.t.ra.values, self.t.dec.values).any())


class FetchTiles(unittest.TestCase):
    def run_with(self, folder, most=1e9, free=1e12):
        t = pd.DataFrame(dict(ra0=[1., 2.], ra1=[2., 3.], dec0=-30., dec1=-29., path=[Path(folder) / f"{k}.parquet" for k in "ab"]))
        asked = []

        def detections(box):
            asked.append(box)
            return pd.DataFrame(dict(ccdnum=[1, 2]))

        with mock.patch.object(E, "detections", detections), mock.patch("builtins.print"), \
                mock.patch.object(E.shutil, "disk_usage", return_value=mock.Mock(free=free)):
            return E.fetch_tiles(t, most, 1), asked

    def test_finished_files_are_not_asked_again(self):
        with tempfile.TemporaryDirectory() as folder:
            ends, asked = self.run_with(folder)
            self.assertEqual((ends["fetched"], len(asked)), (2, 2))
            ends, asked = self.run_with(folder)
            self.assertEqual((ends["kept"], len(asked)), (2, 0))

    def test_it_stops_at_the_byte_limit_and_on_a_full_disk(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self.run_with(folder, most=1e6)[0]["over budget"], 2)
            self.assertEqual(self.run_with(folder, free=19e9)[0]["disk nearly full"], 2)


if __name__ == "__main__":
    unittest.main()
