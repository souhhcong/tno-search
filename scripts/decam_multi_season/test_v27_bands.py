"""Check merging of independent per-distance anchor maps and retention of weaker distant seeds."""
from __future__ import annotations

import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v27_bands as bands


def info(peak, n):
    return (np.array([[peak, 5., -np.inf]]), np.array([[n-1, 0, 0]], np.int32),
            np.full((n, 3), n), np.full((n, 2, 9), n), 0, 0, 2, 10., 12.)


class TestBands(unittest.TestCase):
    def test_offsets_ties_masks(self):
        best, ids, params, models, *_ = bands.merge([info(5., 2), info(6., 3), info(7., 4)])
        np.testing.assert_array_equal(best, [[7., 5., -np.inf]])
        np.testing.assert_array_equal(ids, [[8, 0, 0]])
        self.assertEqual(params[ids[0, 0], 0], 4)
        self.assertEqual(models[ids[0, 1], 0, 0], 2)
        self.assertIsNone(bands.merge([None, None]))
        with self.assertRaises(ValueError):
            bands.merge([info(5., 2), None])

    def test_distant_shortlist_survives(self):
        def extract(*args, **kwargs):
            return [args[9]], info(8. if args[9] == 180 else 5., 1)

        with patch.object(bands.v17_search, "_extract_anchor_and_map", extract), \
                patch.object(bands.v17_gpu, "_load_metal", return_value=None), \
                patch.object(bands.search, "rerank", side_effect=lambda *a: a[3]):
            with bands.enabled(bands.ARMS["three"]):
                seeds, merged = bands.v17_search._extract_anchor_and_map(
                    None, 4.2, 26000, False, 1., 2., 3., (), (), 180., 2000., tol=1.5)
            self.assertEqual(seeds, [180, 350, 750])
            self.assertEqual(merged[0][0, 0], 8.)
            self.assertIs(bands.v17_search._extract_anchor_and_map, extract)


if __name__ == "__main__":
    unittest.main()
