"""The v38 GPU median must equal np.nanmedian up to depth 256 and never fall back to CPU unasked. Needs Metal."""

import sys
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
import v38_process as v38  # noqa: E402


class Median256Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.median = v38.Median()  # fails, not skips, without a GPU

    def test_matches_numpy(self):
        rng = np.random.default_rng(38)
        for depth in (1, 2, 16, 17, 32, 33, 64, 100, 200, 256):
            a = rng.normal(0, 30, (depth, 45, 73)).astype(np.float32)
            a[rng.random(a.shape) < 0.25] = np.nan
            a[:, :3] = np.nan
            a[:, 5] = 3.5
            a[:, 7] = -0.0
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                want = np.nanmedian(a, axis=0)
            with patch.object(v38, "STRIP_FLOATS", max(depth * 73 * 7, 1)):
                got = self.median(a)
            np.testing.assert_array_equal(got, want, err_msg=f"depth={depth}")

    def test_from_images_and_min_n_match_numpy(self):
        rng = np.random.default_rng(138)
        for depth in (1, 3, 16, 17, 48, 100):
            a = rng.normal(0, 30, (depth, 45, 73)).astype(np.float32)
            a[rng.random(a.shape) < 0.35] = np.nan
            a[:, :3] = np.nan
            a[:, 5] = 3.5
            a[:, 7] = -0.0
            images = [a[k].copy() for k in range(depth)]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                base = np.nanmedian(a, axis=0)
            valid_n = np.isfinite(a).sum(axis=0)
            for mn in (1, 3):
                want = np.where(valid_n >= mn, base, np.nan).astype(np.float32)
                with patch.object(v38, "STRIP_FLOATS", max(depth * 73 * 7, 1)):
                    got = self.median.from_images(images, min_n=mn)
                np.testing.assert_array_equal(got, want, err_msg=f"from_images depth={depth} min_n={mn}")

        p_gpu = v38.Preparation(object())
        p_cpu = v38.Preparation(None)
        v38.Preparation.median = self.median
        imgs = [rng.normal(0, 10, (20, 30)).astype(np.float32) for _ in range(20)]
        imgs[0][2:6, 2:6] = np.nan
        imgs[1][2:6, 2:6] = np.nan
        with patch("numpy.nanmedian", side_effect=AssertionError("ran on the CPU")):
            got_gpu = p_gpu.template_from_images(imgs, min_n=3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got_cpu = p_cpu.template_from_images(imgs, min_n=3)
        np.testing.assert_array_equal(got_gpu, got_cpu)

    def test_too_many_exposures_stop(self):
        p = v38.Preparation(object())
        v38.Preparation.median = self.median
        with patch("numpy.nanmedian", side_effect=AssertionError("ran on the CPU")):
            out = p.template(np.ones((256, 4, 4), np.float32))
            self.assertEqual(out.shape, (4, 4))
            with self.assertRaises(ValueError):
                p.template(np.ones((257, 4, 4), np.float32))

    def test_cpu_mode_explicit(self):
        p = v38.Preparation(None)
        rng = np.random.default_rng(39)
        a = rng.normal(0, 10, (40, 8, 8)).astype(np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            want = np.nanmedian(a, axis=0)
        np.testing.assert_array_equal(p.template(a), want)


if __name__ == "__main__":
    unittest.main()
