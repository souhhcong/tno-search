"""The live detector (detector.THREE) against saved results on a synthetic sky. Needs the GPU.

test_detector.json was saved from v27_three as validated, before detector.py replaced its run-time patches.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

import near_des  # noqa: E402
import linker  # noqa: E402
import detector  # noqa: E402
from detector import THREE, Band, Detector  # noqa: E402
from linker import ControlBatch, V17Config, search_v17  # noqa: E402
from test_linker_gpu import WHERE  # noqa: E402
from test_radial_linker import sky  # noqa: E402

CFG = V17Config(static_mask=False)


def runs(layers, orders, detector=None):
    with ControlBatch(layers, detector) as batch:
        return [search_v17(layers, CFG, anti_parallax=anti, order=order, batch=batch, **WHERE)
                for order in orders for anti in (False, True)]


def rows(results):
    return [[[c[k] for k in ("score", "e0", "n0", "ve", "vn", "dist_au")] for c in found] for found in results]


def contents(maps):
    n, h, w = maps.shape
    address = near_des.detector.library().near_contents(maps.handle)
    return np.ctypeslib.as_array((ct.c_uint16 * (2*n*h*w)).from_address(address)).view(np.float16).reshape(n, h, w, 2)


class TestDetector(unittest.TestCase):
    def assert_saved(self, name, results):
        saved = json.loads(Path(__file__).with_suffix(".json").read_text())[name]
        got = rows(results)
        self.assertEqual([len(found) for found in got], [len(found) for found in saved])
        for a, b in zip(got, saved, strict=True):
            np.testing.assert_allclose(np.reshape(a, (-1, 6)), np.reshape(b, (-1, 6)), rtol=1e-6)

    def test_translated_tracks_share_a_group(self):
        models = np.zeros((3, 2, 16))
        models[1, 0] += 24
        models[2, 1, :8] = np.arange(8) * 3
        paths, shift, bounds, members = near_des.group_tracks(models, np.arange(8), 1.8, 2.4)
        self.assertEqual(len(paths), 2)
        self.assertEqual(shift[1].tolist(), [24, 0])
        self.assertCountEqual([sorted(members[a:b]) for a, b in zip(bounds, bounds[1:])], [[0, 1], [2]])

    def test_near_neighbours_match_brute_force(self):
        coords = np.random.default_rng(42).normal(size=(2000, 5))
        reps = np.arange(0, len(coords), 41)
        bounds, members = near_des.neighbours(coords, reps, 1.2)
        for i, rep in enumerate(reps):
            want = np.flatnonzero(np.linalg.norm(coords-coords[rep], axis=1) <= 1.2)
            np.testing.assert_equal(np.sort(members[bounds[i]:bounds[i+1]]), want)

    def test_near_grid_stride_and_cap(self):
        p = np.arange(16*6*8, dtype=np.float32).reshape(16, 6, 8)
        f = np.ones_like(p)
        p[0, 0, 0] = np.nan
        f[1, 2, 2] = 0
        maps = near_des.PackedMaps(p, f, 300.)
        maps.fill(np.tile([0, 0, 4, 3], (16, 1)))
        packed = contents(maps)
        expected = np.minimum(p[:, ::2, ::2], 300.)
        expected[0, 0, 0] = expected[1, 1, 1] = 0
        np.testing.assert_equal(packed[..., 0], expected.astype(np.float16))
        np.testing.assert_equal(packed[..., 1], expected > 0)

    def test_strips_pack_like_the_masked_field(self):
        import test_strip_tiles

        case = test_strip_tiles.StripTiles
        case.setUpClass()
        self.addCleanup(case.tearDownClass)
        for name in test_strip_tiles.WINDOWS:
            layer, psi, phi = case().tile(name)
            tile, field = (near_des.PackedMaps(*maps, 4.) for maps in (
                (layer.psi, layer.phi), (np.ascontiguousarray(psi), np.ascontiguousarray(phi))))
            some = np.tile([30, 20, 200, 90], (16, 1))
            tile.fill(some)
            inside = contents(tile).copy()
            for maps in (tile, field):
                maps.fill(np.tile([0, 0, *maps.shape[:0:-1]], (16, 1)))
            np.testing.assert_array_equal(contents(tile), contents(field))
            np.testing.assert_array_equal(inside[:, 20:90, 30:200], contents(field)[:, 20:90, 30:200])
            self.assertEqual(np.count_nonzero(inside), np.count_nonzero(inside[:, 20:90, 30:200]))

    def test_strip_pixels_equal_the_masked_field(self):
        import test_strip_tiles

        case = test_strip_tiles.StripTiles
        case.setUpClass()
        self.addCleanup(case.tearDownClass)
        rng = np.random.default_rng(3)
        for name in test_strip_tiles.WINDOWS:
            layer, psi, phi = case().tile(name)
            y, x = (rng.integers(n, size=(3000, 5, 16)) for n in layer.psi.shape[1:])
            k = np.arange(16)
            np.testing.assert_array_equal(layer.psi[k, y, x], psi[k, y, x])
            np.testing.assert_array_equal(layer.phi[k, y, x], phi[k, y, x])

    def test_packed_maps_are_freed(self):
        psi = np.ones((16, 1000, 1000), np.float32)
        allocated = detector.library().near_allocated
        allocated.restype = ct.c_long

        def pack():
            packed = near_des.PackedMaps(psi, psi, 4.)
            packed.fill(np.tile([0, 0, 500, 500], (16, 1)))

        pack()
        before = allocated()
        with ThreadPoolExecutor(1) as pool:
            for _ in range(4):
                pack()
                pool.submit(pack).result()
            self.assertLess(allocated() - before, 4*16*500*500)

    def test_a_scan_reads_only_what_was_packed(self):
        rng = np.random.default_rng(1)
        psi = 2*rng.normal(size=(16, 400, 500)).astype(np.float32)
        phi = np.ones_like(psi)
        t = np.linspace(-1, 1, 16)
        slopes = rng.uniform(-40, 40, (300, 2))
        models = slopes[:, :, None]*t + 12*np.array([[1.], [-1.]])*t**2
        offsets = np.rint(models).astype(np.int32)
        order = rng.permutation(16)
        fill = near_des.PackedMaps.fill
        whole = lambda maps, rects: fill(maps, np.tile([0, 0, 250, 200], (16, 1)))
        results = []
        for method in (fill, whole):
            with mock.patch.object(near_des.PackedMaps, "fill", method):
                cache = {}
                results.append([near_des.scan(psi, phi, offsets, 100, 80, 50, 40, step=2, cap=4., floor=.5, anchor_cache=cache,
                                              perm=perm, map_token=0, bank=(offsets, None, models),
                                              halves=np.split(np.arange(16), 2), settings=near_des.NearDES())
                                for perm in (None, order)])
        self.assertTrue(np.isfinite(results[0][0][0]).any())
        self.assertLess(np.count_nonzero(contents(cache["maps"])[..., 1] == 0), 1)
        np.testing.assert_equal(results[0], results[1])

    def test_half_scan_matches_brute_force(self):
        rng = np.random.default_rng(5)
        maps = rng.uniform(.5, 2, (16, 40, 50, 2)).astype(np.float16)
        maps[..., 0] -= 1
        paths = rng.integers(-6, 7, (30, 2, 8)).astype(np.int32)
        nights = rng.permutation(16)[:8]
        scan = near_des.HalfScan(paths, 24, 20)
        got, ids = scan(near_des.upload(maps), maps.shape[:3], nights, 12, 9, 4., 0.)
        y, x = np.mgrid[9:29, 12:36]
        p, f = maps[nights].astype(np.float64).transpose(3, 0, 1, 2)
        k = np.arange(8)
        want = np.array([p[k, y[..., None]+dy, x[..., None]+dx].sum(-1)/np.sqrt(f[k, y[..., None]+dy, x[..., None]+dx].sum(-1))
                         for dx, dy in paths])
        best = want.max(0)
        np.testing.assert_allclose(got[best > .1], best[best > .1], rtol=2e-3)
        np.testing.assert_array_equal(ids[best > .1], want.argmax(0)[best > .1])

    def test_overlapping_bands_are_refused(self):
        with self.assertRaises(ValueError):
            Detector((Band(500.0, 1.0, 10, 5), Band(400.0, 1.0, 10, 5)), 300, 3)

    def test_matches_the_saved_search(self):
        rng = np.random.default_rng(8)
        layers = [replace(L, psi=1.9 * L.psi + rng.normal(size=L.psi.shape).astype(np.float32)) for L in sky(0.0)]
        orders = [None, [[1, 0, *range(2, len(L.mjd))] for L in layers],
                  [rng.permutation(len(L.mjd)).tolist() for L in layers]]
        before = {k: getattr(linker, k) for k in dir(linker)}
        plain = runs(layers, orders)
        got = runs(layers, orders, THREE)
        self.assertGreater(len(got[0]), 0)
        self.assertNotEqual(got, plain)
        self.assertEqual(before, {k: getattr(linker, k) for k in dir(linker)})
        self.assert_saved("all_seasons", got)
        self.assertEqual(got, runs(layers, orders, THREE))
        self.assertEqual(plain, runs(layers, orders))
        single = runs(layers[:1], [None, orders[2][:1]], THREE)
        self.assert_saved("one_season", single)


if __name__ == "__main__":
    unittest.main()
