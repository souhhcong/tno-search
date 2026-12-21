"""Metal anchor check against independently pooled full-resolution images."""
import os
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import v25_pool
import v23_gpu
from decam_multi_season import v17_gpu, v13_gpu
from test_v23_gpu import scan, tracks


def reference(p, f):
    n, h, w = p.shape
    y, x = np.mgrid[0:h:3, 0:w:3]
    out_p, out_f = np.zeros_like(p), np.zeros_like(f)
    best = np.full((n, *y.shape), -np.inf)
    for dy, dx in [(0, 0)] + [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]:
        yy, xx = y + dy, x + dx
        inside = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        yy, xx = yy.clip(0, h-1), xx.clip(0, w-1)
        a, b = p[:, yy, xx], f[:, yy, xx]
        ok = inside & np.isfinite(a) & np.isfinite(b) & (b > 0)
        z = np.divide(a, np.sqrt(np.where(ok, b, 1)), where=ok, out=np.full_like(a, -np.inf))
        better = z > best
        np.copyto(best, z, where=better)
        np.copyto(out_p[:, ::3, ::3], a, where=better)
        np.copyto(out_f[:, ::3, ::3], b, where=better)
    return out_p, out_f


class Pool(TestCase):
    def test_scan(self):
        self.assertEqual(os.environ.get("V10_DEVICE"), "metal")
        rng = np.random.default_rng(524)
        f = rng.uniform(.1, 3, (9, 151, 155)).astype("f")
        p = rng.normal(size=f.shape).astype("f") * np.sqrt(f)
        p[:, ::13, ::11] = np.nan
        f[:, 7:16, :] = 0
        f[:, ::11, ::17] = -1
        f[:, ::8, ::15] = np.inf
        offsets = tracks(9, step=.55, reach=6)
        for step, order in [(3, None), (3, rng.permutation(9)), (2, None)]:
            with self.subTest(step=step, shuffled=order is not None), patch.object(
                    v13_gpu, "scan_anchor_gpu", side_effect=AssertionError("unexpected fallback")):
                expected = reference(p, f) if step == 3 else (p, f)
                args = (offsets, 0, 0, 52, 51)
                kw = dict(step=step, cap=4., floor=1., perm=order)
                with patch.object(v17_gpu, "_load_metal", v23_gpu.load):
                    h, t = scan(*expected, *args, **kw)
                    with v25_pool.enabled():
                        other, track = scan(p, f, *args, **kw)
                    self.assertIs(v17_gpu._load_metal, v23_gpu.load)
                self.assertGreater(np.isfinite(h).sum(), 100)
                np.testing.assert_array_equal(other.view("u4"), h.view("u4"))
                np.testing.assert_array_equal(track, t)


if __name__ == "__main__":
    main()
