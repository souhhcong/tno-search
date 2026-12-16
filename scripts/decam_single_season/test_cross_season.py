import unittest
from unittest.mock import patch
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

import cross_season as cs
import numpy as np
from cross_fit import fit
from cross_plan import merge, tier
from v9_motion import Projection


class TestCross(unittest.TestCase):
    def setUp(self):
        self.t = 57702.0 + np.array([-373, -368, -363, 280, 290, 360, 370, 375])
        self.job = dict(
            name="a",
            ref=57702.0,
            q=[1.0, 2.0, 0.01, 0.02, 0.001],
            point=[8.0, -43.0],
            tier=0,
            score=2.0,
            rank=0.7,
            aliases=[],
        )

    def test_queue(self):
        self.assertEqual(
            [
                tier(0.85, None),
                tier(0.4, 2),
                tier(0.7, None),
                tier(0.4, 1),
                tier(0.4, None),
            ],
            [0, 0, 1, 1, 2],
        )
        rows = merge([dict(self.job, tier=1, name="b"), self.job])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["aliases"], ["b"])

    def test_coverage(self):
        s = cs.stats(self.t, 57702, np.r_[np.nan, np.nan, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0])
        self.assertFalse(s["accepted"])
        self.assertFalse(cs.stats(self.t, 57702, np.r_[100.0, np.zeros(7)])["accepted"])
        self.assertTrue(cs.stats(self.t, 57702, np.full(8, 3.0))["accepted"])

    def test_shifted_origin(self):
        q = np.array(self.job["q"])
        m = Projection(self.t, 57702, self.job["point"])
        off = np.array([27.0, -24.0])
        shape = (8, 2, 2)
        # Capture sampling coordinates for an exact trial without allocating full maps.
        coords = []

        def sample(a, xy, order):
            coords.append(xy[:, 0])
            return np.ones(1) * a[0, 0]

        with (
            patch("v9_link.alternatives", return_value=q[None]),
            patch("v9_link.map_coordinates", side_effect=sample),
        ):
            pos, neg = cs.search(
                None, m, (np.full(shape, 3.0), np.ones(shape), 0.5), q, off
            )
        np.testing.assert_allclose(
            np.array(coords[:8])[:, ::-1], (m.track(q) - off) * [-2, 2] + 0.5, atol=1e-6
        )
        self.assertTrue(pos["accepted"])
        self.assertFalse(neg["accepted"])

    def test_reserve_fixed(self):
        q = [2.0, 3.0, 0.02, 0.03, 0.001]
        with (
            patch("cross_season.np.load") as load,
            patch("cross_season.search") as search,
            patch("cross_season.stamps"),
            patch("cross_season.save"),
            patch(
                "cross_season.measure",
                return_value=({"nights": 0, "score": None, "accepted": False}, None),
            ) as measure,
        ):
            from pathlib import Path

            with patch("cross_season.build", return_value=(Path("dummy"), [0.0, 0.0])):
                load.return_value.__enter__.return_value = {"mjd": self.t}
                for ok in [True, False]:
                    cs.evaluate(self.job, "reserve", dict(accepted=ok, q=q))
                    np.testing.assert_array_equal(
                        measure.call_args.args[3], q if ok else self.job["q"]
                    )
                search.assert_not_called()

    def test_orbit(self):
        q = np.array(self.job["q"])
        t = np.r_[self.t, 57684.0, 57701.0, 57722.0]
        m = Projection(t, 57702, self.job["point"])
        rows = np.column_stack([t, m.track(q)]).tolist()
        self.assertEqual(fit(self.job, q, rows[:2])["status"], "insufficient peaks")
        self.assertLess(fit(self.job, q, rows)["rms_arcsec"], 0.3)
