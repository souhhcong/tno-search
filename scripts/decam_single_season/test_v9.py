"""Run with .venv/bin/python -B -m unittest discover -s scripts -p test_v9.py."""

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from v9.code.artifacts import mask_impulses
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from v9_rank import FEATURES, fit, follow, labeled, morphology, predict


class TestStrict(unittest.TestCase):
    def test_grid_and_models(self):
        # Run in an isolated interpreter because the frozen search uses
        # modules with the same names as V9.
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                """
import sys
sys.path.insert(0,'scripts/common/v9/code')
from refine import grid_tracks,within
from s2_common import escape_speed,offsets
import numpy as np
t=np.array([57682.,57694.,57701.,57708.,57723.])
off,p,m=grid_tracks(t,57702.,1.,3.)
assert np.all(np.linalg.norm(p[:,1:],axis=1)<=escape_speed(p[:,0])+1.e-12)
np.testing.assert_array_equal(off,np.rint(m))
for q,a in zip(p[::400],m[::400]):
    np.testing.assert_allclose(a,(offsets(t,57702.,q[0]).T+q[1:,None]*(t-57702))*[[-1],[1]])
v=within(np.ones((2,3,2)),np.array([.05,.1]))
np.testing.assert_allclose(np.linalg.norm(v,axis=2),np.array([[.05]*3,[.1]*3]))
""",
            ],
            check=True,
        )

    def test_native_mask(self):
        a = np.random.default_rng(23).normal(size=(201, 201))
        yy, xx = np.indices(a.shape)
        a += 80 * np.exp(-((xx - 90) ** 2 + (yy - 80) ** 2) / (2 * 1.8**2))
        a[30, 30] += 100
        a[130:132, 140:142] += 50
        mask_impulses(a, 4.25)
        self.assertTrue(np.isnan(a[30, 30]) and np.isnan(a[131, 141]))
        self.assertTrue(np.isfinite(a[80, 90]))

    def test_real_split_pixel(self):
        p = Path("data/common/field_runs/e1/raw/c4d_161127_005222_S23_img.fits")
        if not p.exists():
            self.skipTest("local E1 pixels unavailable")
        from a_tracks import out, read, w
        from a_tracks import predict as path

        if not (out / "spot.json").exists():
            self.skipTest("local centroid unavailable")
        q = np.array(read(out / "tracks.json")["new"]["bound"])
        with fits.open(p) as f:
            a = f[1].data.astype(float)
            x, y = np.rint(
                WCS(f[1].header).world_to_pixel_values(
                    *w.pixel_to_world_values(
                        *(path([57719.034633407406], q)[0] + [0, 1.26])
                    )
                )
            ).astype(int)
            a[fits.getdata(str(p).replace("_img", "_dqm"), 1) != 0] = np.nan
            self.assertTrue(np.isfinite(a[y, x]))
            mask_impulses(a, f[1].header["FWHM"])
            self.assertTrue(np.isnan(a[y, x]))

    def test_broad_and_missing(self):
        a = np.zeros((6, 33))
        a[:, 0] = 3
        self.assertFalse(morphology(a)[1])
        a[:2, 17:] = 2
        self.assertTrue(morphology(a)[1])
        a[:, 17:] = np.nan
        self.assertFalse(morphology(a)[1])
        self.assertIsNone(follow(np.array([1.0, 2.0, np.nan])))
        self.assertEqual(follow(np.array([0.0, 0.0, 100.0]))["season_floor"], 0)

    def test_learning(self):
        rows = [
            {
                "features": {k: float(i) for k in FEATURES},
                "control": i < 0,
                "score": 6.0,
                "truth": None if i < 0 else i,
            }
            for i in [-2, -1, 1, 2]
        ]
        model = fit(rows, FEATURES)
        self.assertLess(predict(rows, model)[0], predict(rows, model)[-1])
        self.assertEqual(len(labeled(rows + [rows[-1], dict(rows[-1], truth=None)])), 4)

    def test_real_diffuse_residual(self):
        from v9_rank import paths, sample
        from v9_search import read

        root = Path("data/decam_single_season/e1_followup")
        path = root / "t-02-04/seed_0/nightly.npz"
        if not path.exists():
            self.skipTest("E1 outer dates unavailable")
        tile = read(root / "predictions.json")["t-02-04"]
        peak = next(r for r in tile["peaks"] if r["index"] == 1)
        with np.load(path) as z:
            q = np.array([peak["old"]])
            tr = paths(q, z["mjd"], float(z["ref"]), tile["point"])
            stamp = sample(z, tr, np.ones(1), rings=True)[0]
        self.assertTrue(morphology(stamp)[1])

    def test_rank_does_not_use_labels(self):
        from v9_rank import apply
        from v9_search import read

        template = {
            "features": dict.fromkeys(FEATURES + ["score", "distance", "rim"], 0.5),
            "extended": False,
        }
        rows = [dict(template, truth=i, follow=None) for i in (None, 42)]
        rows.append(
            dict(template, truth=None, follow=follow(np.array([1.0, 2.0, 3.0])))
        )
        apply(rows, read(Path("scripts/common/v9/model.json")))
        self.assertEqual(rows[0]["rank"], rows[1]["rank"])
        self.assertNotIn("season_rank", rows[0])
        self.assertIn("season_rank", rows[-1])

    def test_actual_tangent_and_derivatives(self):
        from s2_common import offsets
        from v5.measure import frame
        from v9_motion import Projection

        times = np.array([57681.0, 57694.0, 57708.0, 57722.0])
        m = Projection(times, 57702.0, (8.0, -43.0))
        q = np.array([205.0, -245.0, 0.25, -0.15, 0.002])
        a, d = m.w.pixel_to_world_values(*q[:2])
        xy = offsets(times, 57702.0, q[4], q[2:4], float(a), float(d))
        ra, dec = frame((float(a), float(d))).pixel_to_world_values(*xy.T)
        np.testing.assert_allclose(
            m.track(q), np.array(m.w.world_to_pixel_values(ra, dec)).T, atol=1e-7
        )
        fn = m.local(q)
        path, j = fn(q)
        np.testing.assert_allclose(path, m.track(q), atol=1e-7)
        for i, step in enumerate([1.0e-4, 1.0e-4, 1.0e-5, 1.0e-5, 1.0e-8]):
            diff = np.eye(5)[i] * step
            np.testing.assert_allclose(
                j[:, :, i],
                (fn(q + diff)[0] - fn(q - diff)[0]) / (2 * step),
                atol=1.0e-5,
            )

    def test_season_constraints(self):
        from v9_link import alternatives, search
        from v9_motion import ESCAPE, Projection, fit

        m = Projection(np.arange(57682.0, 57723.0, 5.0), 57702.0, (8.0, -43.0))
        q = np.array([0.0, 0.0, 0.0, 0.0, 0.0005])
        trial = alternatives(m, q)
        self.assertTrue(len(trial) > 1)
        self.assertTrue(np.all((trial[:, 4] >= 0.0005) & (trial[:, 4] <= 0.004)))
        self.assertTrue(
            np.all(
                np.linalg.norm(trial[:, 2:4], axis=1)
                <= ESCAPE * trial[:, 4] ** 1.5 + 1e-10
            )
        )
        blank = np.zeros((9, 400, 400))
        fallback, status = fit(m, blank, blank, 0.5, q)
        self.assertEqual(status, "coverage")
        np.testing.assert_array_equal(fallback, q)
        other = Projection(np.arange(58062.0, 58071.0), 57702.0, (8.0, -43.0))
        self.assertEqual(
            search(m, other, (blank, np.ones_like(blank), 0.5), q), [None, None]
        )
