"""Numerical checks for shifted grids, exact propagation and coverage gates."""

import unittest

import numpy as np
from scipy.ndimage import map_coordinates
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from v9_motion import Projection
from v10_evaluate import identify
from v10_joint import combine, project, sample_trials


class TestJoint(unittest.TestCase):
    def test_projection_and_interpolation(self):
        m = Projection(57702.0 + np.array([-720.0, -2.0, 700.0]), 57702.0, [7.0, -43.0])
        q = np.array(
            [[51.0, 2.0, 0.01, -0.03, 0.001], [50.0, 4.0, -0.01, 0.01, 0.0013]]
        )
        b, v = project(m, q)
        t = np.stack([m.track(a) for a in q])
        for k, dt in enumerate(m.dt[:, 0]):
            xyz = b + v * dt + q[:, 4:] * m.delta[k]
            np.testing.assert_allclose(
                xyz[:, :2] * np.degrees(1.0) * 3600 / xyz[:, 2:], t[:, k], atol=1.0e-8
            )
        p = np.random.default_rng(2026).normal(size=(3, 600, 640)).astype(np.float32)
        f = np.full_like(p, 4.0)
        f[1] = 0.0
        origin = np.array([48.0, -4.0])
        sn = sample_trials((m, p, f, origin, 0.5), q, b, v)
        self.assertTrue(np.isnan(sn[:, 1]).all())
        for k in [0, 2]:
            xy = (t[:, k] - origin) * [-2, 2] + [319.5, 299.5]
            ref = map_coordinates(p[k], xy[:, ::-1].T, order=1) / 2
            np.testing.assert_allclose(sn[:, k], ref, atol=1.0e-6)

    def test_capped_sign_and_coverage(self):
        a = np.array([[3, 3, 3, 10, 3, np.nan], [np.nan, 3, 3, 10, 3, 3]])
        dt = np.array([-3, -2, 1, 2, 3, 4])
        s, n, valid = combine(a, dt, -1, False)
        np.testing.assert_array_equal(n, [5, 5])
        np.testing.assert_array_equal(s, [-16, -16])
        np.testing.assert_array_equal(valid, [True, False])

    def test_no_duplicate_credit(self):
        m = Projection(np.array([57000.0, 57702.0, 58400.0]), 57702.0, [8.0, -42.0])
        f = dict(e0=1.0, n0=2.0, ve=0.02, vn=0.01, inv_d=0.001)
        rows = [{"index": i, "5": {"q": list(f.values()), "score": i}} for i in (1, 2)]
        hits, other = identify(rows, "5", [f], m)
        self.assertEqual(hits, {0: 2})
        self.assertFalse(other)

    def test_setup_cost(self):
        from v10_joint import faster

        profile = dict(
            seeds=100, cpu=dict(setup=0, total=10), metal=dict(setup=2, total=5)
        )
        self.assertEqual(faster(profile, 10), "cpu")
        self.assertEqual(faster(profile, 100), "metal")

    def test_batched_peak_boundaries(self):
        from unittest.mock import Mock

        from v10_gpu import Metal

        gpu = object.__new__(Metal)
        gpu.m = Mock()

        def evaluate(n, states, result):
            self.assertEqual(n, 24)
            result[:] = 0
            result[:, 0] = np.arange(n)
            result[:, 1] = 5
            return 0

        gpu.m.evaluate.side_effect = evaluate

        def peak(n, sign):
            return np.zeros((n, 5)), np.ones((n, 3)), np.zeros((n, 3)), sign

        pos, empty, neg = gpu.select_batch([peak(12, 1), peak(0, 1), peak(12, -1)])
        gpu.m.evaluate.assert_called_once()
        np.testing.assert_array_equal(pos[0], np.arange(4, 12))
        np.testing.assert_array_equal(neg[0], np.arange(8))
        self.assertEqual(len(empty[0]), 0)

    def test_grid_profile_and_shortlist(self):
        from v9_link import alternatives
        from v10_joint import grid_model

        m = Projection(
            57702.0 + np.array([-20, -16, -8, 0, 5, 11, 16, 21]), 57702.0, [8.0, -43.0]
        )
        q = np.array([51.0, -34.0, 0.016, -0.03, 0.002])
        packed = grid_model(m, q)
        self.assertEqual(packed.shape, (42,))
        g = packed[13:38].reshape(5, 5)
        r = g[4, :2] @ np.linalg.inv(g[:2, :2])
        slope = -(g[4, 2:4] - r @ g[:2, 2:4]) / (g[4, 4] - r @ g[:2, 4])
        j = m.local(q)(q)[1].reshape(-1, 5)
        np.testing.assert_allclose(
            slope, -np.linalg.lstsq(j[:, [0, 1, 4]], j[:, 2:4], rcond=None)[0][2]
        )
        full = alternatives(m, q)
        subset = full[::53]
        ids = np.rint((subset[:, 2:4] - q[2:4]) * 365.25 / 0.8).astype(int) + 62
        np.testing.assert_allclose(
            alternatives(m, q, indices=ids[:, 0] * 125 + ids[:, 1]), subset, atol=1e-13
        )

    def test_fit_geometry(self):
        from v10_refit import pack

        m = Projection(57702.0 + np.arange(-4, 4), 57702.0, [8.0, -43.0])
        q = np.array([1.0, 1.0, 0.01, -0.02, 0.001])
        f = np.ones((8, 256, 256), np.float32)
        row, trans, old = pack((m, None, f, [0.0, 0.0], 0.5), q, 1)
        nights = row[19:].reshape(8, 18)
        x = np.array([0.12, 0.01, -0.08, 0.12, 0.03])
        step = (nights[:, 3:13].reshape(-1, 2, 5) @ x) / (1 + nights[:, 13:] @ x)[
            :, None
        ]
        np.testing.assert_allclose(old + step, m.local(q)(q + trans @ x)[0], atol=1e-10)
        f[:4] = 0
        self.assertIsNone(pack((m, None, f, [0.0, 0.0], 0.5), q, -1))
