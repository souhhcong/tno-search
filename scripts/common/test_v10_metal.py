"""Real GPU results against the CPU reference. Skipped only without a device."""

import contextlib
import ctypes
import importlib.util
import io
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import ndimage
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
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


    def test_combined_steps(self):
        """The fused kernels against the numpy and ndimage steps they replace."""
        rng, gpu = self.rng, self.gpu
        a = self.image.copy()
        med = rng.normal(300, 9, (4, 5)).astype(np.float32)
        ref = a - ndimage.zoom(med, np.array(a.shape) / med.shape, order=1)
        ref *= 1.7
        gpu.flatten(a, med, 1.7)
        np.testing.assert_array_equal(a, ref)

        def mad(x):
            return np.nanmedian(np.abs(x - np.nanmedian(x)))

        tmpl = rng.normal(size=a.shape).astype(np.float32)
        tmpl[40:44, 60:66] = tmpl[-1, -1] = 900
        tmpl[10, :50] = np.nan
        stars = gpu.stars(tmpl, 6)
        cut = tmpl > 30 * (1.4826 * mad(tmpl))
        np.testing.assert_array_equal(
            stars, ndimage.binary_dilation(cut, iterations=6)
        )
        ref = a - tmpl
        ref[stars] = np.nan
        got = gpu.difference(a, tmpl, stars)
        np.testing.assert_array_equal(a, ref)
        self.assertEqual(got, mad(ref))
        for cut in (2.0, 2.4):
            y, x = gpu.maxima(tmpl, cut)
            for b, c in zip((y, x), staged("artifacts").local_maxima(tmpl, cut)):
                np.testing.assert_array_equal(b, c)
        self.assertGreater(len(y), 100)
        num, den = gpu.blur(self.image, 1.3)
        ref = np.where(den > 0.9, num / np.maximum(den, 1e-6), np.nan)
        np.testing.assert_array_equal(gpu.homogenize(self.image, 1.3), ref)

    def test_night(self):
        k = np.exp(-0.5 * (np.arange(-8, 9) / 2.5) ** 2)
        k /= k.sum()
        for n in (1, 2, 3, 5):
            d = self.rng.normal(size=(n, 130, 170)).astype(np.float32)
            d[0, 20:30] = np.nan
            d[:, 50:60, 70:90] = np.nan
            d[0, ::17, ::19] = 60
            sigma = np.linspace(0.8, 1.4, n).astype(np.float32)
            # coadd() and combine() of s2_process.py
            w = np.array([1 / s**2 for s in sigma])[:, None, None] * np.isfinite(d)
            z = np.nan_to_num(d)
            mean = (z * w).sum(0) / np.maximum(w.sum(0), 1e-12)
            if n >= 3:
                w = w * (np.abs(z - mean) * np.sqrt(w) < 5)
            total = w.sum(0)
            comb = (z * w).sum(0) / np.maximum(total, 1e-12)
            var = np.where(total > 0, 1 / np.maximum(total, 1e-12), np.inf)
            ok = np.isfinite(var)
            ref = []
            for x, kernel in ((comb / var, k), (1 / var, k**2)):
                x = ndimage.convolve1d(np.where(ok, x, 0), kernel, axis=1)
                ref.append(ndimage.convolve1d(x, kernel, axis=0))
            psi, phi = self.gpu.combine(list(d), list(sigma), k)
            np.testing.assert_array_equal(psi, ref[0])
            np.testing.assert_array_equal(phi, ref[1])
            snr = psi / np.sqrt(np.maximum(phi, 1e-30))
            m = phi > 0.5 * np.nanmedian(phi[phi > 0])
            self.assertEqual(
                self.gpu.noise(psi, phi), np.median(np.abs(snr[m] - np.median(snr[m])))
            )

    def test_smoothing_rounding(self):
        """Unrounded sums, since float32 output hides almost every mismatch."""
        for r in (3, 8):
            k = np.exp(-0.5 * (np.arange(-r, r + 1) / (r / 3)) ** 2)
            k /= k.sum()
            a = self.rng.normal(size=20000)
            line = np.pad(a, r, mode="symmetric")
            out = np.empty_like(a)
            self.gpu.lib.smooth_line(
                line.ctypes.data + 8 * r, len(a), np.ascontiguousarray(k), r, out
            )
            np.testing.assert_array_equal(out, ndimage.convolve1d(a, k))

    def test_ccd_window(self):
        """First and repeat visits both match the full-frame steps."""
        from v10_process import Preparation

        stage = staged("artifacts")
        rng = np.random.default_rng(5)
        h, w = 1400, 900
        raw = rng.normal(200, 8, (h, w)).astype(np.float32)
        raw[rng.integers(0, h, 900), rng.integers(0, w, 900)] += 4000
        raw[300:420, 200:420] = np.nan
        opened = []

        class Fake:
            def open(self, *_):
                def decode(win, address):
                    x0, x1, y0, y1 = win
                    opened.append((x1 - x0) * (y1 - y0))
                    cut = np.ascontiguousarray(raw[y0:y1, x0:x1])
                    ctypes.memmove(address, cut.ctypes.data, cut.nbytes)
                    return True

                return raw.shape, decode

        prep = Preparation(self.gpu, Fake())
        prep.tick(None)
        clean = raw.copy()
        med = self.gpu.blocks(clean)
        med = np.where(np.isfinite(med), med, np.nanmedian(med))
        self.gpu.flatten(clean, med, 1.3)
        self.assertGreater(stage.mask_impulses(clean, 4.0), 500)
        modules = dict(artifacts=stage, resample=staged("resample"))
        with tempfile.NamedTemporaryFile() as f, patch.dict(sys.modules, modules):
            for y0, x0 in ((-30, -20), (500, 350), (h - 200, w - 170), (250, 180)):
                j, i = np.mgrid[0:10, 0:9] * 25.0
                v, u = y0 + 0.98 * j + 0.04 * i + 0.4, x0 + 0.97 * i - 0.03 * j + 0.2
                coords = v, u, np.linspace(0, 9, 180), np.linspace(0, 8, 160)
                ref = np.full((190, 170), np.nan, np.float32)
                self.gpu.place(clean, 0.8, *coords, 2.2, ref[5:185, 4:164])
                got = np.full_like(ref, np.nan)
                view = got[5:185, 4:164]
                self.assertTrue(prep.ccd(f.name, "", 1.3, 4.0, coords, 2.2, view))
                np.testing.assert_array_equal(got, ref)
                self.assertTrue(np.isfinite(ref).any())
        self.assertEqual(opened[0], h * w)
        self.assertLess(max(opened[1:]), h * w / 4)

    def test_cropped_placement(self):
        """Smoothing only the overlap gives the full-image result everywhere."""
        h, w = self.image.shape
        num, den = self.gpu.blur(self.image, 0.8)
        for y0, x0 in ((-40, -30), (200, 310), (h - 60, w - 50), (h + 90, 0)):
            # A rotated, sheared mesh that can leave the image on any side.
            j, i = np.mgrid[0:7, 0:8] * 20.0
            v, u = y0 + 0.97 * j + 0.06 * i + 0.3, x0 + 0.98 * i - 0.05 * j + 0.7
            gy, gx = np.linspace(0, 6, 121), np.linspace(0, 7, 141)
            y, x = self.gpu.mesh(v, u, gy, gx)
            rep, foot = self.gpu.sample(num, den, (y, x))
            rep = (rep / np.maximum(foot, 1e-6)).astype(np.float64) * 3.1
            rep = rep.astype(np.float32)
            ref = np.full((130, 150), -7, np.float32)
            ok = (foot > 0.99) & np.isfinite(rep)
            ref[3:124, 5:146][ok] = rep[ok]
            got = np.full_like(ref, -7)
            self.gpu.place(self.image, 0.8, v, u, gy, gx, 3.1, got[3:124, 5:146])
            np.testing.assert_array_equal(got, ref)
            self.assertEqual(ok.any(), y0 < h)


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

    def test_pruned_search(self):
        """A floor may hide lower scores but never changes a seed."""
        from v10_gpu import grid_search, track_groups

        stage = staged("fast_stack")
        rng = np.random.default_rng(13)
        for nights in (8, 6):
            t = np.linspace(-20, 21, nights)
            v = np.stack(np.meshgrid(*[np.arange(-1.4, 1.41, 0.03)] * 2), -1)
            tracks = np.rint(v.reshape(-1, 2, 1) * t).astype(int)
            tracks = np.concatenate((tracks, tracks[::7]))  # exact ties
            phi = rng.uniform(2, 6, (nights, 190, 200)).astype(np.float32)
            psi = (rng.normal(size=phi.shape) * np.sqrt(phi)).astype(np.float32)
            phi[:, 60:70, 80:90] = 0
            phi[: nights // 2, :, 120:150] = 0  # the bound is loose at edges
            for k, (x, y) in enumerate(tracks[3111].T):
                psi[k, 90 + y, 100 + x] = 12
                psi[k, 70 + y, 90 + x] = -12
            p, f = stage.prepare(psi, phi)
            x, y = tracks[:, 0] + 40, tracks[:, 1] + 40
            self.assertIsNotNone(track_groups(x, y, 200, 190))
            with patch.dict(sys.modules, fast_stack=stage):
                args = (p, f, tracks, 40, 40, 110, 100)
                with contextlib.redirect_stdout(io.StringIO()):
                    full = grid_search(*args, threads=2)
                    fast = grid_search(*args, threads=2, floor=4.99)
            for sign in (1, -1):
                (a, i), (b, j) = full[sign], fast[sign]
                seeds = a >= 4.99999
                self.assertGreater(seeds.sum(), 5)
                np.testing.assert_array_equal(a[seeds], b[seeds])
                np.testing.assert_array_equal(i[seeds], j[seeds])
                self.assertTrue((b[~seeds] < 4.99999).all())
        # Scattered tracks share no useful bound and use the full scan.
        x, y = rng.integers(30, 90, (2, 900, 6))
        self.assertIsNone(track_groups(x, y, 200, 190))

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
