"""An X2 field brings its own dates, seasons, shuffles and folders, and leaves nothing behind for the next tile."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

import fake_tiles as t5  # noqa: E402
import search_tile  # noqa: E402
import search_x2  # noqa: E402

LO, HI = 57100.0, 57110.0  # April 2015
ROW = dict(field="f000-00", tile="t+00+00", ra=180.0, dec=-1.0, seasons=3, coverage=1.0)
DES_ROW = dict(field="c2", tile="t+01+00", ra=30.0, dec=-5.0, seasons=3)


def layer(nights: int, seen: int):
    """A map layer of 0.5-arcmin pixels whose first `seen` nights are valid everywhere."""
    phi = np.zeros((nights, 21, 21), np.float32)
    phi[:seen] = 1.0
    return SimpleNamespace(name="2016", mjd=LO + np.arange(nights) + 0.2, psi=phi, phi=phi, pix=30.0)


class TestX2Field(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(t5.use, "e1")
        root = Path(tmp.name).resolve()
        for target, name, value in ((search_x2, "OUT", root / "three"), (search_x2, "DATA", root), (search_x2, "REPO", root),
                                    (search_tile, "DATA", root), (t5, "SEASON_RAW", root)):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        folder = root / "three" / ROW["field"]
        folder.mkdir(parents=True)
        rows = [dict(key=f"c4d_{i}", ccd="S1", path=f"c4d_{i}_S1_img.fits", ra=180.0, dec=-1.0, mjd=mjd, filter="VR", exptime=60.0)
                for i, mjd in enumerate((56750.0, LO + 1, LO + 2, HI + 30, 57470.0))]
        (folder / "inventory.json").write_text(json.dumps(rows))
        (folder / "tiles.json").write_text(json.dumps([ROW]))
        (folder / "layout.json").write_text(json.dumps(dict(ra=180.0, dec=-1.0, lo=LO, hi=HI, anchor_season=2015)))
        self.source = search_x2.X2Field(ROW["field"]).link()

    def test_layers_by_season(self):
        dates = {name: [r["mjd"] for r in rows] for name, rows in self.source.by_layer.items()}
        self.assertEqual(dates, {"2016": [LO + 1, LO + 2], "15_17": [56750.0, 57470.0]})

    def test_selecting_a_tile_sets_everything_and_des_gets_it_all_back(self):
        perms = [[1, 0]]
        with patch.object(search_x2, "burst_perms", return_value=perms):
            search_tile.use(ROW, source=self.source)
            self.assertEqual((t5.LO, t5.HI, t5.REF), (LO, HI, LO + 5))
            self.assertEqual(t5.LAYERS, ("2016", "15_17"))
            self.assertEqual(t5.layer_perms([]), perms)
            for name, count in (("2016", 2), ("15_17", 2)):
                self.assertEqual(len(json.loads((t5.raw_dir(name, (1250, 950)) / "plan.json").read_text())), count)
            search_tile.use(DES_ROW)
            self.assertEqual((t5.LO, t5.HI, t5.REF), (57680.0, 57724.0, 57702.0))
            self.assertEqual(t5.layer_perms([]), [])
            self.assertIs(t5.T.source, t5.DES)
            self.assertEqual(t5.T.others, search_tile.C2)

    def test_coverage_scales_with_a_short_burst(self):
        for source, row, nights, seen, want in ((self.source, ROW, 4, 3, 1.0), (self.source, ROW, 4, 2, 0.0),
                                                (self.source, ROW, 9, 4, 0.0), (None, DES_ROW, 4, 4, 0.0), (None, DES_ROW, 9, 5, 1.0)):
            with self.subTest(field=row["field"], nights=nights, seen=seen):
                search_tile.use(row, source=source)
                self.assertEqual(search_tile._covered_fraction(row, layer(nights, seen)), want)

    def test_seasons_split_in_november(self):
        dates = [57100.0, 57180.0]  # April and June 2015, on either side of the DES split
        self.assertEqual(len(set(self.source.season_ids(dates))), 1)
        self.assertEqual(len(set(t5.DES.season_ids(dates))), 2)

    def test_an_unknown_field_without_a_source_is_refused(self):
        with self.assertRaisesRegex(ValueError, "not a DES field"):
            search_tile.use(ROW)

    def test_same_distance_limit_as_the_search(self):
        self.assertEqual(search_x2.D_MIN, search_tile.D_MIN)


if __name__ == "__main__":
    unittest.main()
