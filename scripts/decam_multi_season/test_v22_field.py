"""Synthetic checks for the field-wide strip builder."""
from pathlib import Path
import unittest

import numpy as np

from v21_grid import grid
from v22_builder import patch
from v22_field import HALO, map_origin, strip_grid, strips


class Strips(unittest.TestCase):
    def test_cores_tile_rows(self):
        for rows, size in ((1000, 300), (999, 1000), (64, 7)):
            parts = strips(rows, size)
            cores = [c for c, _ in parts]
            self.assertEqual(cores[0][0], 0)
            self.assertEqual(cores[-1][1], rows)
            self.assertTrue(all(a[1] == b[0] for a, b in zip(cores, cores[1:])))
            for (c0, c1), (b0, b1) in parts:
                self.assertEqual(b0, max(0, c0 - HALO))
                self.assertEqual(b1, min(rows, c1 + HALO))

    def test_strip_grid_matches_field_grid(self):
        centre, dims = (54.3, -29.1), (9000, 7000)
        field = grid(centre, dims)
        for rect in ((0, 9000, 0, 1064), (1234, 7001, 3000, 4100), (17, 33, 6950, 7000)):
            x0, x1, y0, y1 = rect
            (east, north), (ext_e, ext_n) = map_origin(dims, rect)
            self.assertEqual((int(2 * ext_e / 0.5), int(2 * ext_n / 0.5)), (x1 - x0, y1 - y0))
            part = strip_grid(centre, dims, rect)
            xy = np.array([[0., 0.], [x1 - x0 - 1, y1 - y0 - 1], [3.25, 7.5]])
            sky = part.all_pix2world(xy, 0)
            np.testing.assert_allclose(field.all_world2pix(sky, 0) - [x0, y0], xy, atol=1e-6)


class Patch(unittest.TestCase):
    def test_field_seeing(self):
        root = Path(__file__).resolve().parents[1] / "common" / "v9" / "code" / "s2_process.py"
        source = patch(root.read_text())
        self.assertIn("FIELD_FWHM = json.load", source)
        self.assertIn("fwhms = FIELD_FWHM.get(key, [])", source)
        self.assertIn("if not psis:", source)
        self.assertIn("nn = FIELD_NIGHTS.get(band, 0)", source)
        self.assertIn("not (np.isfinite(s) and s > 0)", source)
        with self.assertRaises(ValueError):
            patch(source)


class Paired(unittest.TestCase):
    def test_to_local_inverts_transport(self):
        from v21_compare import transport
        from v22_paired import to_local

        local, shared = (55.1, -28.4), (54.27, -29.1)
        en = np.array([[0., 0.], [280., -275.], [-1200., 900.]])
        np.testing.assert_allclose(to_local(transport(local, shared), transport(local, shared)(en)), en, atol=1e-6)

    def test_merged_ids_and_noise_seed(self):
        from v22_paired import merged

        a = dict(meta=dict(seed=7), fakes=[dict(id=0), dict(id=1)])
        b = dict(meta=dict(seed=7), fakes=[dict(id=0)])
        out = merged([a, b])
        self.assertEqual([f["id"] for f in out["fakes"]], [100000, 100001, 200000])
        with self.assertRaises(ValueError):
            merged([a, dict(meta=dict(seed=8), fakes=[])])


if __name__ == "__main__":
    unittest.main()
