"""The GPU median must equal np.nanmedian and never run on the CPU unasked. Needs a working GPU."""

import unittest
import warnings
from unittest.mock import patch

import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
import v16_process as v16


class MedianTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.median = v16.Median()  # fails, not skips, without a GPU

    def test_matches_numpy(self):
        rng = np.random.default_rng(16)
        for depth in (1, 2, 15, 16, 17, 22, 28, 31, 32):
            a = rng.normal(0, 30, (depth, 301, 257)).astype(np.float32)
            a[rng.random(a.shape) < 0.3] = np.nan
            a[:, :5] = np.nan
            a[:, 7] = 3.5
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                want = np.nanmedian(a, axis=0)
            with patch.object(v16, "STRIP", 257 * 40):
                np.testing.assert_array_equal(self.median(a), want, err_msg=str(depth))

    def test_too_many_exposures_stop(self):
        p = v16.Preparation(object())
        p.median = self.median
        with patch("numpy.nanmedian", side_effect=AssertionError("ran on the CPU")):
            p.template(np.ones((32, 4, 4), np.float32))
            with self.assertRaises(ValueError):
                p.template(np.ones((33, 4, 4), np.float32))

    def test_auto_refused(self):
        with patch.dict("os.environ", {"V10_DEVICE": "auto"}), self.assertRaises(SystemExit):
            v16.main()


if __name__ == "__main__":
    unittest.main()
