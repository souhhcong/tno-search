"""field_gpu on Metal must reproduce the CPU map building exactly. Fails without a working GPU."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import field  # noqa: E402
import field_gpu  # noqa: E402
import psf_stamps  # noqa: E402
from test_field_maps import frames_with_source  # noqa: E402

TMP = tempfile.TemporaryDirectory()
GPU = field_gpu.Gpu(TMP.name)


def same(a, b):
    return np.asarray(a).tobytes() == np.asarray(b).tobytes()


class Medians(unittest.TestCase):
    def test_median_and_mad_match_numpy(self):
        rng = np.random.default_rng(1)
        for n in (1, 2, 3, 10, 11, 100_000, 100_001):
            x = (rng.normal(0, 3, n)*rng.choice([1, 1e-3, 1e3], n)).astype(np.float32)
            tie = rng.random(n) < .1
            x[tie] = np.round(x[tie])   # ties, and -0 from rounding small negatives
            x[:2] = -0.0
            med, mad = GPU.median(x, mad=True)
            want = np.median(x)
            self.assertTrue(same(med, want), n)
            self.assertTrue(same(mad, np.median(np.abs(x - float(want)))), n)

    def test_masked_and_nan_median(self):
        rng = np.random.default_rng(2)
        x = rng.normal(5, 1, (300, 200)).astype(np.float32)
        x[rng.random(x.shape) < .2] = np.nan
        keep = rng.random(x.shape) < .7
        self.assertTrue(same(GPU.median(x), np.nanmedian(x)))
        self.assertTrue(same(GPU.median(x, np.isfinite(x) & keep), np.median(x[np.isfinite(x) & keep])))
        self.assertTrue(np.isnan(GPU.median(x, np.zeros(x.shape, bool))))
        self.assertTrue(np.isnan(GPU.median(np.full(5, np.nan, np.float32))))
        for zeros in ([-0.0], [-0.0, -0.0], [-1, -0.0, 1], [-1, -0.0, -0.0, 1]):
            z = np.array(zeros, np.float32)
            self.assertTrue(same(GPU.median(z), np.median(z)), zeros)

    def test_stack_median(self):
        rng = np.random.default_rng(3)
        for n in (1, 2, 5, 26):
            st = rng.normal(0, 1, (n, 60, 70)).astype(np.float32)
            st[rng.random(st.shape) < .3] = np.nan
            st[:, 0, 0] = np.nan
            st[:, 1, 1] = -0.0
            ref, count = field.stack_median(st)
            want = np.ma.median(np.ma.masked_invalid(st), axis=0).filled(np.nan)
            self.assertTrue(same(ref, want), n)
            got, gc = GPU.stack_median(st)
            self.assertTrue(same(ref, got), n)
            np.testing.assert_array_equal(count, gc)


class Filters(unittest.TestCase):
    def test_max_filter(self):
        rng = np.random.default_rng(4)
        a = rng.normal(0, 1, (123, 77)).astype(np.float32)
        a[rng.random(a.shape) < .1] = -np.inf
        for size in (3, 5, 9, 21):
            self.assertTrue(same(GPU.max_filter(a, size), nd.maximum_filter(a, size=size)), size)
        b = rng.random((90, 110)) < .01
        np.testing.assert_array_equal(GPU.max_filter_bool(b, 9), nd.maximum_filter(b, size=9))
        with self.assertRaises(ValueError):
            GPU.max_filter(np.full((30, 30), np.nan, np.float32), 5)

    def test_bilinear_exact(self):
        rng = np.random.default_rng(5)
        data = rng.normal(1000, 30, (3, 200, 150)).astype(np.float32)
        data[0, rng.random((200, 150)) < .02] = np.nan
        n = 200_000
        loc = np.stack([rng.uniform(0, 199 - 1e-9, n), rng.uniform(0, 149 - 1e-9, n)])
        loc[:, :500] = np.floor(loc[:, :500])   # integer points
        loc[:, 500:600] = [[0.], [148.999999]]
        got = GPU.bilinear(data, loc)
        for k in range(3):
            self.assertTrue(same(got[k], nd.map_coordinates(data[k], loc, order=1)), k)
        with self.assertRaises(ValueError):
            GPU.bilinear(data, np.array([[199.5], [3.]]))

    def test_gaussian_within_one_ulp(self):
        """Not exact (float-float against SciPy's double), which is why field.py keeps it on the CPU."""
        rng = np.random.default_rng(6)
        a = rng.normal(0, 10, (300, 260)).astype(np.float32)
        for sig in (0.6, 1.1, 2.3):
            d = GPU.gaussian(a, sig).view(np.int32).astype(np.int64) - nd.gaussian_filter(a, sig).view(np.int32)
            self.assertLessEqual(np.abs(d).max(), 1)


class Pipeline(unittest.TestCase):
    def test_star_library_identical(self):
        rng = np.random.default_rng(7)
        img = rng.normal(0, 5, (700, 600)).astype(np.float32)
        yy, xx = np.mgrid[:700, :600]
        for _ in range(60):
            y, x, f = rng.uniform(30, 670), rng.uniform(30, 570), rng.uniform(2e3, 2e4)
            img += (f/(2*np.pi*1.7**2)*np.exp(-((yy-y)**2 + (xx-x)**2)/(2*1.7**2))).astype(np.float32)
        img[rng.random(img.shape) < .001] = np.nan
        a = psf_stamps.extract_star_library(img, 4.0, 5e4)
        b = field_gpu.star_library(GPU, img, 4.0, 5e4)
        self.assertGreater(len(a.stars), 5)
        self.assertEqual((a.sigma_sky, a.used_fallback, len(a.stars)), (b.sigma_sky, b.used_fallback, len(b.stars)))
        for s, t in zip(a.stars, b.stars):
            self.assertEqual((s.x_ccd, s.y_ccd, s.fwhm_meas, s.ellipticity), (t.x_ccd, t.y_ccd, t.fwhm_meas, t.ellipticity))
            self.assertTrue(same(s.stamp, t.stamp))

    def test_filter_frames_identical(self):
        rows, fr = frames_with_source([6, 5, 4, 3])
        fr[1, :5] = np.nan
        for template in (("band_median",), ("other_nights", 3)):
            p, f = field.filter_frames(rows, fr.copy(), *template)
            q, g = field.filter_frames(rows, fr.copy(), *template, gpu=GPU)
            self.assertTrue(same(p, q) and same(f, g), template)


if __name__ == "__main__":
    unittest.main()
