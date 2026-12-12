"""Real GPU results against the CPU reference. Skipped only without a device."""

import contextlib
import importlib.util
import io
import sys
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import ndimage
from v10_prep_gpu import Backend, MetalError


def backend():
    if sys.platform != "darwin":
        raise unittest.SkipTest("Metal needs macOS")
    try:
        return Backend()
    except MetalError as exc:
        # Broken shaders must fail the suite rather than look like no GPU.
        if exc.code == 1:
            raise unittest.SkipTest("no Metal device") from exc
        raise


def staged(name):
    """Import a V9 stage module, which shares its name with an older script."""
    path = Path(__file__).parent / "v9/code" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpu = backend()
        rng = cls.rng = np.random.default_rng(123)
        a = rng.normal(300, 20, (540, 700)).astype(np.float32)
        a[::2, ::13] = np.nan
        a[100:160] = np.nan
        a[300, 200:210] = 6e4
        cls.image = a

    def test_blur(self):
        a = self.image
        for sigma in (0.54, 0.8, 1.019, 1.326, 3.9):
            got = self.gpu.blur(a, sigma)
            for x, y in zip(got, (np.nan_to_num(a), np.isfinite(a)), strict=True):
                np.testing.assert_array_equal(
                    x, ndimage.gaussian_filter(y.astype(np.float32), sigma)
                )

    def test_block_medians(self):
        for shape, offset in (((540, 700), 0), ((256, 128), 1e4)):
            a = self.image[: shape[0], : shape[1]] + np.float32(offset)
            a[:128, :128] = np.nan
            a[128:256, :100] = 12
            h, w = shape[0] // 128, shape[1] // 128
            cut = a[: h * 128, : w * 128].reshape(h, 128, w, 128)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                ref = np.nanmedian(cut.transpose(0, 2, 1, 3).reshape(h, w, -1), axis=2)
            np.testing.assert_array_equal(self.gpu.blocks(a), ref)

    def test_template(self):
        for depth in (1, 4, 7, 16):
            cube = self.rng.normal(size=(depth, 90, 110)).astype(np.float32)
            cube[::2, ::3] = np.nan
            cube[:, 0] = np.nan
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                ref = np.nanmedian(cube, axis=0)
            np.testing.assert_array_equal(self.gpu.template(cube), ref)

    def test_interpolation(self):
        grid = self.rng.normal(size=(5, 7)).astype(np.float32)
        shape = (640, 897)
        np.testing.assert_array_equal(
            self.gpu.zoom(grid, shape),
            ndimage.zoom(grid, np.array(shape) / grid.shape, order=1),
        )
        num, den = self.gpu.blur(self.image, 0.8)
        coords = [
            self.rng.uniform(-1, n, (400, 300)).astype(np.float32)
            for n in self.image.shape
        ]
        for got, a in zip(self.gpu.sample(num, den, coords), (num, den), strict=True):
            np.testing.assert_array_equal(
                got, ndimage.map_coordinates(a, coords, order=1)
            )
        y, x = np.linspace(0, 24, 199), np.linspace(0, 31, 213)
        v, u = self.rng.normal(size=(2, 25, 32))
        idx = np.array(np.meshgrid(y, x, indexing="ij"), dtype=np.float32)
        for a, got in zip((v, u), self.gpu.mesh(v, u, y, x), strict=True):
            np.testing.assert_array_equal(
                got, ndimage.map_coordinates(a, idx, order=1, output=np.float32)
            )


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend()

    def test_grid_search(self):
        from v10_gpu import grid_search

        stage = staged("fast_stack")
        rng = np.random.default_rng(11)
        for nights in (8, 6):  # the shader is specialized for eight nights
            phi = rng.uniform(2, 6, (nights, 180, 190)).astype(np.float32)
            psi = (rng.normal(size=phi.shape) * np.sqrt(phi)).astype(np.float32)
            phi[:, 60:70, 80:90] = 0
            psi[0, 5, :] = np.nan
            tracks = rng.integers(-30, 31, (6000, 2, nights))
            # Repeated tracks tie exactly, which exercises the CPU recheck.
            tracks[4000:] = tracks[:2000]
            for k, (x, y) in enumerate(tracks[1234].T):
                psi[k, 90 + y, 100 + x] = 9
            p, f = stage.prepare(psi, phi)
            with patch.dict(sys.modules, fast_stack=stage):
                args = (p, f, tracks, 35, 35, 110, 100)
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    got = grid_search(*args, threads=2)
                ref = stage.search(*args, threads=2)
            self.assertIn(ref[1][1][55, 65], (1234, 5234))
            tied = {s: (b >= 5) & (j < 2000) for s, (b, j) in ref.items()}
            # Count each sign's ties, so losing either flag is noticed.
            self.assertTrue(all(t.any() for t in tied.values()))
            self.assertGreaterEqual(
                int(out.getvalue().split()[-1]), (tied[1] | tied[-1]).sum()
            )
            for sign in (1, -1):
                (a, i), (b, j) = got[sign], ref[sign]
                seeds = b >= 5
                self.assertGreater(seeds.sum(), 5)
                np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)
                np.testing.assert_array_equal(a >= 5, seeds)
                np.testing.assert_array_equal(i[seeds], j[seeds])

    def test_joint_scores(self):
        from v9_link import alternatives
        from v9_motion import Projection
        from v10_gpu import Metal
        from v10_joint import combine, project, sample_trials, score_batch

        rng = np.random.default_rng(12)
        ref, q = 57702.0, np.array([12.0, -9.0, 0.012, -0.02, 0.002])
        groups = []
        for years in (0, 1, 2):
            days = np.array([-20, -15, -8, -3, 4, 9, 14, 20.0])
            if years:
                days += 365.25 * years * np.where(np.arange(8) < 4, -1, 1)
            m = Projection(ref + days, ref, [8.0, -43.0])
            f = rng.uniform(2, 6, (8, 420, 420)).astype(np.float32)
            p = (rng.normal(size=f.shape) * np.sqrt(f)).astype(np.float32)
            f[2, :, 200:215] = 0
            for k, (e, n) in enumerate(m.track(q)):
                x, y = round(209.5 - e), round(209.5 + n)
                p[k, y - 1 : y + 2, x - 1 : x + 2] += 4 * np.sqrt(f[k, y, x])
            groups.append((m, p, f, [0.0, 0.0], 1.0))
        seeds = [(q, 1), (q, -1), (q + [3, 5, 0.002, 0.001, 0], 1)]
        cpu = score_batch(groups, seeds, None)
        self.assertGreater(cpu[0]["5"]["score"], 12)
        for generate in (True, False):
            gpu = Metal(groups, generate=generate)
            self.assertEqual(score_batch(groups, seeds, gpu), cpu)
        # Finalists are rescored on the CPU, so check the raw GPU sums as well.
        trial = alternatives(groups[0][0], q)
        base, v = project(groups[0][0], trial)
        states = np.column_stack((base, v, trial[:, 4])).astype(np.float32)
        raw = np.empty((len(trial), 4), np.float32)
        self.assertEqual(gpu.m.evaluate(len(trial), np.ascontiguousarray(states), raw), 0)
        total, count, ok = 0, 0, True
        for i, g in enumerate(groups):
            sums, n, valid = combine(
                sample_trials(g, trial, base, v), g[0].dt[:, 0], 1, i == 0
            )
            total, count, ok = total + sums, count + n, ok & valid
            if i:
                got = raw[:, 2 * i - 2 : 2 * i]
                np.testing.assert_array_equal(got[:, 1] > 0, ok)
                np.testing.assert_array_equal(got[ok, 1], count[ok])
                np.testing.assert_allclose(got[ok, 0], total[ok], atol=2e-3)
                self.assertGreater(ok.sum(), 100)


if __name__ == "__main__":
    unittest.main()
