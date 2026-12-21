"""Synthetic tests for the exploratory motion bank and its Metal kernels."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v26_search as search
from decam_multi_season import v13_gpu, v17_gpu


class TestMotionBank(unittest.TestCase):
    def test_physical_paths(self):
        dt = np.array([-20., -13., -6., 0., 7., 11., 18.])
        par = np.column_stack((-3350*dt, -920*dt+21*dt**2))
        for sign in (1, -1):
            paths, params, models = search.motion_bank(dt, sign*par, 1.25, 2.8, 180., 2000., 5018.)
            z, ve, vn = params.T
            self.assertTrue(np.all(np.hypot(ve, vn) <= 5018*z**1.5 + 1e-9))
            self.assertTrue(np.all((z >= 1/2000) & (z <= 1/180)))
            self.assertLess(1/z.max(), 185.)
            self.assertGreater(1/z.min(), 1800.)
            expected = np.stack((-(sign*z[:, None]*par[:, 0]+ve[:, None]*dt),
                                 sign*z[:, None]*par[:, 1]+vn[:, None]*dt), axis=1)
            np.testing.assert_allclose(models, expected)
            np.testing.assert_array_equal(paths, np.rint(expected/1.25))

    def test_invalid(self):
        dt = np.arange(5.)
        with self.assertRaises(ValueError):
            search.motion_bank(dt, np.zeros((5, 2)), 1., 2., 180., 2000., 5018.)


def dense(psi, phi, offsets, w, h, floor):
    """Brute force on a small, possibly uncovered crop starting at scan pixel (0, 0)."""
    high = np.full((h, w), -np.inf, np.float32)
    ids = np.zeros((h, w), np.int32)
    y, x = np.indices((h, w))
    for i, (dx, dy) in enumerate(offsets):
        p, f = np.zeros_like(high), np.zeros_like(high)
        for k in range(len(psi)):
            a, b = (x+dx[k])*2, (y+dy[k])*2
            ok = (a >= 0) & (b >= 0) & (a < psi.shape[2]) & (b < psi.shape[1])
            q, r = psi[k, b[ok], a[ok]], phi[k, b[ok], a[ok]]
            valid = (r >= 6.104e-5) & np.isfinite(q) & np.isfinite(r)
            lim = 4*np.sqrt(np.maximum(r, 0))
            p[ok] += np.where(valid, np.clip(q, -lim, lim), 0).astype(np.float16)
            f[ok] += np.where(valid, r, 0).astype(np.float16)
        score = p / np.sqrt(np.maximum(f, 1e-30))
        update = (f > 0) & (score >= floor) & (score > high)
        high[update], ids[update] = score[update], i
    return high, ids


class TestDirect(unittest.TestCase):
    def test_odd_edges_nights_and_masks(self):
        rng = np.random.default_rng(420)
        for n in (9, 14):
            p, f = (rng.normal(size=(n, 32, 67))*2).astype('f'), rng.uniform(0.1, 4, (n, 32, 67)).astype('f')
            p[:, :4] = np.nan
            f[:, :, 18:21] = 1e-8
            f[:, :, 28:31] = np.inf
            f[:, :, -5:] = -1
            p[0, 6, 8] = 200
            offs = rng.integers(-3, 4, size=(23, 2, n), dtype=np.int32)
            offs[1] = offs[0]
            perm = rng.permutation(n)
            a, b = dense(p[perm], f[perm], offs, 35, 17, 1.7)
            kw = dict(perm=perm) if search.v23_gpu.HAS_PERM else {}
            if not kw:
                p, f = p[perm], f[perm]
            with search.enabled(dict(spacing=2.8, planes=3)), patch.object(
                    v13_gpu, "scan_anchor_gpu", side_effect=AssertionError("unexpected fallback")):
                c, d = v17_gpu.scan_anchor_gpu(p, f, offs, 0, 0, 35, 17, floor=1.7, **kw)
            self.assertGreater(np.isfinite(a).sum(), 100)
            np.testing.assert_allclose(c, a, rtol=2e-6)
            np.testing.assert_array_equal(b, d)

    def test_local_velocity(self):
        # The older public driver passes ordered maps without a batch token.
        # Call the native v23 ABI directly there to exercise the lifetime of the wrappers.
        import ctypes as ct
        n = 5
        dt = np.arange(-2., 3.)
        order = np.array([4, 0, 2, 1, 3], np.uint32)
        p = np.zeros((n, 32, 32), np.float32)
        f = np.ones_like(p)
        for k, t in enumerate(dt.astype(int)):
            p[order[k], 15-t, 17+t] = 3.
        layer = SimpleNamespace(mjd=dt, pix=.5, origin_e=0., origin_n=0.,
                                psi=SimpleNamespace(shape=p.shape, order=order))
        seed = dict(e=0., n=0., ve=0., vn=0., inv_d=.002)
        info = (None, np.zeros((1, 1), int), None, np.zeros((1, 2, n)), 8, 8, 2, 16., 16.)
        with patch.object(search.v23_gpu, "HAS_PERM", True):
            lib = search.load(5, True)
        native = lib.v17_scan_anchor_u8
        stub = np.zeros(2, np.uint32)
        shifts = np.arange(n, dtype=np.uint32)*81
        try:
            code = native(p, f, order, 42, n, 32, 32, 9, 9, 8, 8, 2, 4., shifts, 1, 1, 1,
                          1, stub.ctypes.data, 1, (ct.c_void_p*5)(*[stub.ctypes.data]*5),
                          (ct.c_size_t*5)(*[stub.nbytes]*5), 0, 0., np.empty(1, 'f'), np.empty(1, 'i'))
            self.assertEqual(code, 0)
            result, = search.rerank(lib, layer, 0., [seed], info, 1)
            self.assertAlmostEqual(result["score"], 3*np.sqrt(n), places=5)
            self.assertEqual(tuple(result[k] for k in ("e", "n", "ve", "vn")), (-.5, -.5, -.5, -.5))
        finally:
            lib.v17_release_maps()


if __name__ == "__main__":
    unittest.main()
