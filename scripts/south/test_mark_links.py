"""Marks enter the links as catalogue rows, and simulated bodies are lost as real asteroids were.
PYTHONPATH=scripts/common .venv/bin/python -B -m unittest scripts.south.test_mark_links"""
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np
import pandas as pd

from scripts.south import detections as D
from scripts.south import mark_links as L
from scripts.south.area import Area
from scripts.south.catalogue import OUT

AREA = Area("develop_a", 260.0, -39.0, boxes=((259.0, 261.0, -40.0, -38.0),), centres=((260.0, -39.0),))
OLD, NEW, OTHER = "c4d_140601_000000_ooi_r_v1", "c4d_150601_000000_ooi_r_v1", "c4d_160601_000000_ooi_r_v1"
EXPOSURES = pd.DataFrame(dict(exposure=[OLD, NEW, OTHER], night=[1, 2, 3], depth95=22.0, fwhm_exposure=1.0, filter="r"))


def asteroids(exposure: str, night: int, margin: float, catalogue: bool, marked: bool) -> pd.DataFrame:
    return pd.DataFrame(dict(exposure=exposure, night=night, new=exposure != OLD, margin=margin, catalogue=catalogue, marked=marked), index=range(20))


class Fates(unittest.TestCase):
    known = pd.concat([asteroids(OLD, 1, -1.0, False, True), asteroids(NEW, 2, -3.0, False, True), asteroids(NEW, 2, -1.0, True, False),
                       asteroids(OTHER, 3, -3.0, False, False)], ignore_index=True)

    def fate(self, exposure: str, mag: float) -> tuple[bool, bool]:
        rows = pd.DataFrame(dict(exposure=[exposure] * 50, mag_auto=mag))
        listed, marked = L.drawn(rows, EXPOSURES, self.known, np.random.default_rng(1))
        self.assertEqual((listed.std(), marked.std()), (0, 0))
        return bool(listed[0]), bool(marked[0])

    def test_bright_and_faint_bodies_meet_different_fates(self):
        self.assertEqual(self.fate(NEW, 19.0), (False, True))
        self.assertEqual(self.fate(NEW, 21.0), (True, False))

    def test_own_exposure_counts_before_others(self):
        self.assertEqual(self.fate(OTHER, 19.0), (False, False))

    def test_old_masks_give_no_marks(self):
        self.assertEqual(self.fate(OLD, 21.0), (False, False))

    def test_only_marks_get_the_larger_errors(self):
        rows = pd.DataFrame(dict(ra=260.0, dec=-39.0, mag_auto=20.0, magerr_auto=0.1), index=range(4000))
        marked = np.arange(4000) < 2000
        out = L.with_marks(AREA, rows, marked, np.random.default_rng(2))
        pd.testing.assert_frame_equal(out[~marked], rows[~marked])
        self.assertAlmostEqual(3600 * (out.dec[marked] + 39).std(), L.PLACE_ERROR, delta=0.005)
        self.assertAlmostEqual((out.mag_auto[marked] - 20).std(), L.TIE_ERROR, delta=0.01)


class Table(unittest.TestCase):
    def test_a_mark_as_bright_as_the_limit_gets_the_limits_magnitude(self):
        chips = pd.DataFrame(dict(key=[NEW[:17]], chip="N1", width=2.0, noise=5.0))
        flux = 5.0 * 2.0 * 10 ** (0.4 * L.DEPTH_TIE)
        marks = pd.DataFrame(dict(key=[NEW[:17]] * 3 + [OLD[:17]], chip="N1", ra=[260.0, 260.1, 270.0, 260.0], dec=-39.0, flux=[flux, 100 * flux, flux, flux],
                                  snr=20.0, wide=1.0, starlike=True))
        with mock.patch.object(L.R, "brought_back", return_value=(chips, marks)), mock.patch.object(L.V, "exposures", return_value=EXPOSURES):
            out = L.table(AREA)
        np.testing.assert_allclose(out.mag_auto, [22.0, 17.0])      # neither the one outside the area nor the old mask's
        self.assertEqual(out.exposure.tolist(), [NEW, NEW])
        self.assertTrue(D.shaped(out.assign(fwhm_exposure=1.0)).all())

    @unittest.skipUnless((OUT / "develop_a" / "marks.parquet").is_file(), "needs the pilot's marks")
    def test_marks_are_loaded_only_when_asked_for(self):
        area = L.area_named("develop_a")
        marks = len(pd.read_parquet(OUT / "develop_a" / "marks.parquet"))
        alone, both = len(D.listed(area)), len(D.listed(replace(area, marks=True)))
        self.assertGreater(both, alone)
        self.assertLessEqual(both, alone + marks)


if __name__ == "__main__":
    unittest.main()
