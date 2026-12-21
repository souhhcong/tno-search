"""The linker on Metal: the anchor scan finds every best track and reads shuffled nights through the order, and wrappers live only per batch.
Needs the GPU, and fails without it."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

import linker_gpu
import path_check as pc
import season_gpu
from linker import ControlBatch, V17Config, search_v17
from test_radial_linker import sky

WHERE = dict(tile_ra=pc.TILE[0], tile_dec=pc.TILE[1], ref_mjd=pc.REF, box_e=(-150.0, 150.0), box_n=(-150.0, 150.0),
             d_min=180.0)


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


def brute_force(psi, phi, offs, x0, y0, width, height, step, cap):
    """Best score and track of each pixel with every track tried, in double precision on the CPU."""
    p, f = psi.astype(float), phi.astype(float)
    good = np.isfinite(p) & np.isfinite(f) & (f > 0)
    p, f = np.where(good, p, 0.0), np.where(good, f, 0.0)
    p = np.clip(p, -cap * np.sqrt(f), cap * np.sqrt(f))[:, ::step, ::step]
    f = f[:, ::step, ::step]
    scores = np.empty((len(offs), height, width))
    for track, (dx, dy) in enumerate(offs):
        cut = [(k, slice(y0 + dy[k], y0 + dy[k] + height), slice(x0 + dx[k], x0 + dx[k] + width)) for k in range(len(p))]
        weight = sum(f[c] for c in cut)
        scores[track] = np.divide(sum(p[c] for c in cut), np.sqrt(weight), out=np.full(weight.shape, -np.inf), where=weight > 0)
    return scores


class TestAnchorScan(unittest.TestCase):
    """The pruned scan finds the best track of every pixel above the floor."""

    def check(self, n, seed, perm=False, floor=3.0):
        offs = tracks(n)
        psi, phi = maps(n, 320, seed, offs)
        order = np.random.default_rng(seed).permutation(n).astype(np.uint32) if perm else np.arange(n, dtype=np.uint32)
        with patch.object(season_gpu, "scan_anchor_gpu", side_effect=AssertionError("fell back to the unpruned scan")):
            high, index = linker_gpu.scan_anchor_gpu(psi, phi, offs, 30, 30, 100, 92, step=2, cap=4.0, floor=floor, perm=order)
        scores = brute_force(psi[order], phi[order], offs, 30, 30, 100, 92, 2, 4.0)
        best = scores.max(axis=0)
        found = np.isfinite(high)
        self.assertGreater(int(found.sum()), 100, "too few pixels above the floor to test anything")
        clear = np.abs(best - floor) > 1e-4
        np.testing.assert_array_equal(found[clear], (best > floor)[clear])
        np.testing.assert_allclose(high[found], best[found], rtol=2e-6)
        chosen = np.take_along_axis(scores, index[None].astype(int), axis=0)[0]
        np.testing.assert_allclose(chosen[found], best[found], rtol=2e-6)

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


class TestControlBatches(unittest.TestCase):
    def test_template_inputs(self):
        from median_template import Template
        from v16_process import Median

        direct, stacked = Template(), Median()
        rng = np.random.default_rng(43)
        for shape, depth in [((5, 7), 1), ((151, 173), 8), ((512, 513), 17), ((256, 256), 32)]:
            images = [rng.standard_normal(shape, dtype=np.float32) for _ in range(depth)]
            for a in images:
                a[rng.random(shape) < 0.3] = np.nan
                a[0, :3] = [np.nan, 0.0, -0.0]
            self.assertEqual(direct(images).tobytes(), stacked(np.stack(images)).tobytes())
        with self.assertRaises(ValueError):
            direct(images + images)
        with self.assertRaises(ValueError):
            direct([images[0].T])

    def test_batched_shuffles_match_copies(self):
        rng = np.random.default_rng(8)
        layers = [replace(L, psi=1.9 * L.psi + rng.normal(size=L.psi.shape).astype(np.float32)) for L in sky(0.0)]
        orders = [
            [[1, 0, *range(2, len(L.mjd))] for L in layers],  # the object is still found
            [rng.permutation(len(L.mjd)).tolist() for L in layers],
            [rng.permutation(len(L.mjd)).tolist() for L in layers],
        ]
        cfg = replace(V17Config(), static_mask=False)
        want = {}
        for i, order in enumerate(orders):
            copies = [replace(L, psi=L.psi[p], phi=L.phi[p]) for L, p in zip(layers, order)]
            for anti in (False, True):
                want[i, anti] = search_v17(copies, cfg, anti_parallax=anti, **WHERE)
        self.assertGreater(len(want[0, False]), 0)
        self.assertNotEqual(want[1, False], want[2, False])
        for _ in range(2):  # a second batch on the same arrays gets a new serial
            with ControlBatch(layers) as batch:
                for (i, anti), found in want.items():
                    got = search_v17(layers, cfg, anti_parallax=anti, order=orders[i], batch=batch, **WHERE)
                    self.assertEqual(got, found, (i, anti))
                # An unbatched search in between, on other arrays, then the batch again.
                self.assertEqual(search_v17(layers, cfg, order=orders[2], **WHERE), want[2, False])
                self.assertEqual(search_v17(layers, cfg, order=orders[1], batch=batch, **WHERE), want[1, False])
        # The same addresses with new contents, in a new batch, are rewrapped and read afresh.
        for L in layers:
            L.psi[...] = L.psi[::-1]
        flipped = [replace(L, psi=L.psi[p], phi=L.phi[p]) for L, p in zip(layers, orders[1])]
        with ControlBatch(layers) as batch:
            self.assertEqual(search_v17(layers, cfg, order=orders[1], batch=batch, **WHERE),
                             search_v17(flipped, cfg, **WHERE))


if __name__ == "__main__":
    unittest.main()
