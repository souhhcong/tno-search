"""Metal must match the CPU field scan exactly. Fails without a working GPU."""
import tempfile
import unittest

import numpy as np

from field_scan import scanner
from test_field_scan import maps


class TestFieldScanMetal(unittest.TestCase):
    def test_exact_parity_irregular_nights_and_ties(self):
        rng = np.random.default_rng(8)
        nights = np.array([0]*9 + [1]*7 + [2]*3 + [3]*12 + [4]*2 + [5])
        p, f = maps(rng, nights, 151, 171)
        shifts = rng.uniform(-8, 8, (9, len(nights), 2))
        shifts[-1] = shifts[0]
        shifts[1] = shifts[0] + 1e-8
        with tempfile.TemporaryDirectory() as d:
            ref = scanner("cpu", d, 101)(p, f, nights, shifts)
            got = scanner("metal", d, 101)(p, f, nights, shifts)
        for a, b in zip(ref, got):
            np.testing.assert_array_equal(a, b)

    def test_rejects_variable_weights(self):
        rng = np.random.default_rng(9)
        nights = np.arange(12)//4
        p, f = maps(rng, nights)
        f[0, 0, 0] = 10
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError, r"\(12\)"):
                scanner("metal", d, 21)(p, f, nights, np.zeros((1, 12, 2)))


if __name__ == "__main__":
    unittest.main()
