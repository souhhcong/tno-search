"""Offline tests for scripts.south.shape."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.south import shape as S


class TestShapeBackfill(unittest.TestCase):
    def test_split_box_covers_large_patch_without_gaps(self) -> None:
        big = (200.0, 209.65, -38.0, -30.0)
        parts = S.split_box(big)
        self.assertGreater(len(parts), 1)
        for r0, r1, d0, d1 in parts:
            self.assertLessEqual(r1 - r0, S.MAX_RA)
            self.assertLessEqual(d1 - d0, S.MAX_DEC)
            self.assertGreater(r1, r0)
            self.assertGreater(d1, d0)
        area_big = (big[1] - big[0]) * (big[3] - big[2])
        area_sum = sum((b[1] - b[0]) * (b[3] - b[2]) for b in parts)
        self.assertAlmostEqual(area_sum, area_big, places=9)
        small = (320.0, 321.2, -35.0, -34.0)
        self.assertEqual(S.split_box(small), [small])

    def test_build_sql_with_and_without_noisy_exclusions(self) -> None:
        box = (320.0, 321.0, -35.0, -34.0)
        sql_3 = S.build_sql(box, "(o.rmag<22.5)", ["exp_a", "exp_b"], three_way=True)
        self.assertIn("join nsc_dr2.exposure e on e.exposure=m.exposure", sql_3)
        self.assertIn("m.exposure not in ('exp_a','exp_b')", sql_3)
        self.assertIn("m.fwhm>=0.59*e.fwhm", sql_3)
        sql_2 = S.build_sql(box, "(o.rmag<22.5)", [], three_way=False)
        self.assertNotIn("nsc_dr2.exposure", sql_2)
        self.assertNotIn("not in", sql_2)
        self.assertIn("m.fwhm>=0.4 and m.fwhm<=4.5", sql_2)

    def test_join_frames_preserves_order_and_deduplicates(self) -> None:
        clean = pd.DataFrame(
            dict(
                exposure=["e2", "e1", "e3"],
                ra=[10.2, 10.1, 10.3],
                dec=[-35.2, -35.1, -35.3],
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "s_1.parquet"
            p2 = Path(tmp) / "s_2.parquet"
            pd.DataFrame(
                dict(
                    exposure=["e1", "e2", "extra"],
                    ra=[10.1, 10.2, 99.0],
                    dec=[-35.1, -35.2, -40.0],
                    class_star=[0.9, 0.8, 0.1],
                    asemi=[0.5, 0.6, 1.0],
                    bsemi=[0.4, 0.5, 0.5],
                    kron_radius=[3.5, 3.6, 5.0],
                )
            ).to_parquet(p1, index=False)
            # e2 duplicated across overlapping tile, e3 unique
            pd.DataFrame(
                dict(
                    exposure=["e2", "e3"],
                    ra=[10.2, 10.3],
                    dec=[-35.2, -35.3],
                    class_star=[0.8, 0.7],
                    asemi=[0.6, 0.45],
                    bsemi=[0.5, 0.4],
                    kron_radius=[3.6, 3.2],
                )
            ).to_parquet(p2, index=False)
            out, rate = S.join_frames(clean, [p1, p2], min_match=1.0)
            self.assertEqual(rate, 1.0)
            self.assertEqual(list(out.columns), list(S.SHAPE_COLS))
            np.testing.assert_allclose(out["class_star"].to_numpy(), [0.8, 0.9, 0.7], rtol=1e-6)
            np.testing.assert_allclose(out["asemi"].to_numpy(), [0.6, 0.5, 0.45], rtol=1e-6)
            with self.assertRaises(RuntimeError):
                S.join_frames(clean, [p1], min_match=0.99)

    def test_noisy_near_caps_by_nmeas(self) -> None:
        box = (266.0, 267.0, -37.0, -36.0)
        bad_df = pd.DataFrame(
            dict(
                exposure=[f"e{i:03d}" for i in range(120)],
                ra=[266.5] * 120,
                dec=[-36.5] * 120,
                nmeas=list(range(120)),
            )
        )
        got = S.noisy_near(box, bad_df, most=80)
        self.assertEqual(len(got), 80)
        self.assertEqual(got[0], "e040")
        self.assertEqual(got[-1], "e119")
        got_no_nmeas = S.noisy_near(box, bad_df.drop(columns=["nmeas"]), most=80)
        self.assertEqual(len(got_no_nmeas), 80)


if __name__ == "__main__":
    unittest.main()
