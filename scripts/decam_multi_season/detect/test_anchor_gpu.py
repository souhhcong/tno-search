"""v23 anchor scan returns the v17 outputs bit for bit. Needs the GPU, and fails without it."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

import anchor_gpu  # noqa: E402
import season_gpu  # noqa: E402
import linker_gpu  # noqa: E402


def scan(psi, phi, *args, perm=None, **kwargs):
    """Exercise native permutations where available and physical shuffles on older drivers."""
    if anchor_gpu.HAS_PERM:
        return linker_gpu.scan_anchor_gpu(psi, phi, *args, perm=perm, **kwargs)
    if perm is not None:
        psi, phi = psi[perm], phi[perm]
    return linker_gpu.scan_anchor_gpu(psi, phi, *args, **kwargs)


def tracks(n: int, step: float = 0.35, reach: float = 14.0) -> np.ndarray:
    """Straight tracks on a velocity grid, offsets per night in scan pixels (step 2), shape (tracks, 2, n)."""
    t = np.sort(np.r_[0.0, 1.0, np.random.default_rng(7).uniform(0.05, 0.95, n - 2)])
    v = np.arange(-reach, reach + 1e-9, step)
    vx, vy = (a.ravel() for a in np.meshgrid(v, v))
    return np.stack([np.rint(vx[:, None] * t), np.rint(vy[:, None] * t)], axis=1).astype(np.int64)


def maps(n: int, size: int, seed: int, offs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0.4, 1.6, (n, size, size)).astype(np.float32)
    psi = (rng.standard_normal((n, size, size)) * np.sqrt(phi)).astype(np.float32)
    for _ in range(40):  # sources moving along grid tracks, some bright enough to pass the floor
        tr = offs[rng.integers(len(offs))]
        y0, x0 = rng.integers(30, size // 2 - 30, 2)  # scan pixels; the maps are sampled every 2nd pixel
        amp = rng.uniform(1.0, 4.0)
        for k in range(n):
            yy, xx = 2 * (y0 + tr[1, k]), 2 * (x0 + tr[0, k])
            psi[k, yy, xx] += amp * phi[k, yy, xx]
    psi[rng.random(psi.shape) < 0.002] = np.nan  # masked pixels
    phi[:, :10, :] = 0.0  # an uncovered strip
    return psi, phi


class TestV23Anchor(unittest.TestCase):
    def run_both(self, psi, phi, offs, perm=None, floor=3.0):
        v17_lib, v23_lib = linker_gpu._load_metal(), anchor_gpu.load()
        self.assertIsNotNone(v17_lib, "v17 Metal library failed to build")
        self.assertIsNotNone(v23_lib, "v23 Metal library failed to build")
        args = (psi, phi, offs, 30, 30, 100, 92)
        kw = dict(step=2, cap=4.0, floor=floor, perm=perm)
        # the pruned kernel must run, not the v13 fallback
        with patch.object(season_gpu, "scan_anchor_gpu", side_effect=AssertionError("v13 fallback")):
            with patch.object(linker_gpu, "_load_metal", lambda: v17_lib):
                h17, i17 = scan(*args, **kw)
            with patch.object(linker_gpu, "_load_metal", lambda: v23_lib):
                h23, i23 = scan(*args, **kw)
        return h17, i17, h23, i23

    def check(self, n, seed, perm=False, floor=3.0):
        offs = tracks(n)
        psi, phi = maps(n, 320, seed, offs)
        order = np.random.default_rng(seed).permutation(n).astype(np.uint32) if perm else None
        h17, i17, h23, i23 = self.run_both(psi, phi, offs, order, floor)
        self.assertGreater(int(np.isfinite(h17).sum()), 100, "too few pixels above the floor to test anything")
        np.testing.assert_array_equal(h17.view(np.uint32), h23.view(np.uint32))
        np.testing.assert_array_equal(i17, i23)

    def test_nine_nights(self):
        self.check(9, 1)

    def test_shuffled_nights(self):
        self.check(9, 2, perm=True)

    def test_other_night_counts(self):
        for n, seed in ((5, 3), (14, 4)):
            with self.subTest(n=n):
                self.check(n, seed)

    def test_low_floor(self):
        self.check(9, 5, floor=1.0)


if __name__ == "__main__":
    unittest.main()
