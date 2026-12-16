"""Reference checks that run even without a Metal device."""

import unittest
from unittest.mock import patch

import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
import v10_process as prep
from scipy import ndimage
from v10_prep_gpu import MetalError


class PrepTests(unittest.TestCase):
    def test_cpu_blur_and_template(self):
        p = prep.Preparation()
        a = np.arange(256, dtype=np.float32).reshape(16, 16)
        a[0, 0] = np.nan
        signal, weight = p.blur(a, 0.8)
        np.testing.assert_array_equal(
            signal, ndimage.gaussian_filter(np.nan_to_num(a), 0.8)
        )
        np.testing.assert_array_equal(
            weight, ndimage.gaussian_filter(np.isfinite(a).astype(np.float32), 0.8)
        )
        np.testing.assert_array_equal(
            p.template(np.stack((a, np.zeros_like(a)))), np.nan_to_num(a) * 0.5
        )

    def test_no_gpu(self):
        with (
            patch("sys.platform", "darwin"),
            patch("os.uname") as system,
            patch(
                "v10_prep_gpu.Backend", side_effect=MetalError("no device")
            ) as backend,
        ):
            system.return_value.machine = "arm64"
            self.assertIsNone(prep.select_backend("cpu"))
            backend.assert_not_called()
            self.assertIsNone(prep.select_backend("auto"))
            with self.assertRaises(MetalError):
                prep.select_backend("metal")
            with self.assertRaises(ValueError):
                prep.select_backend("unknown")

    def test_template_depth(self):
        p = prep.Preparation(object())
        a = np.arange(17 * 3 * 3, dtype=np.float32).reshape(17, 3, 3)
        np.testing.assert_array_equal(p.template(a), a[8])


if __name__ == "__main__":
    unittest.main()
