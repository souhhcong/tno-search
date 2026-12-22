"""Synthetic checks for building a field in strips and cutting tiles out of them."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

import field_strips
from field_strips import HALO, Planes, assemble, copy_rows, map_origin, strips
from sky_grid import PIX, grid
from strip_builder import patch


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

    def test_map_origin_places_the_strip_on_the_field_grid(self):
        centre, dims = (54.3, -29.1), (9000, 7000)
        for x0, x1, y0, y1 in ((0, 9000, 0, 1064), (1234, 7001, 3000, 4100), (17, 33, 6950, 7000)):
            (east, north), (half_e, half_n) = map_origin(dims, (x0, x1, y0, y1))
            self.assertEqual((int(2*half_e/PIX), int(2*half_n/PIX)), (x1-x0, y1-y0))
            middle = grid(centre, dims).all_pix2world([[(x0+x1-1)/2, (y0+y1-1)/2]], 0)
            np.testing.assert_allclose(grid(centre, (1, 1)).all_world2pix(middle, 0)[0]*[-PIX, PIX], [east, north], atol=1e-6)


class Footprints(unittest.TestCase):
    def measure(self, paths, dims=(100, 80)):
        with mock.patch.object(field_strips, "DATA", self.data), \
             mock.patch.object(field_strips, "footprint", side_effect=self.footprint) as measured, \
             mock.patch.object(field_strips.inspect, "getsource", return_value="same code"):
            found = field_strips.footprints(paths, grid((54.3, -29.1), dims), dims)
        return found, [c.args[0] for c in measured.call_args_list]

    @staticmethod
    def footprint(path, target):
        return (1, 2, 3, path.stat().st_size), 1.1 if path.name == "a" else None

    def test_only_new_or_changed_images_are_measured(self):
        with tempfile.TemporaryDirectory() as folder:
            self.data = Path(folder).resolve() / "data"
            self.data.mkdir()
            a, b, outside = self.data / "a", self.data / "b", self.data.parent / "outside"
            for path in (a, b, outside):
                path.write_text("image")
            link = self.data.parent / "link"
            link.symlink_to(a)
            first, measured = self.measure([a, b, outside])
            self.assertEqual(first, [((1, 2, 3, 5), 1.1), ((1, 2, 3, 5), None), ((1, 2, 3, 5), None)])
            self.assertCountEqual(measured, [a, b, outside])
            self.assertEqual(self.measure([link, b]), (first[:2], []))
            self.assertEqual(self.measure([outside])[1], [outside])
            b.write_text("changed image")
            self.assertEqual(self.measure([b, a]), ([((1, 2, 3, 13), None), first[0]], [b]))
            self.assertEqual(self.measure([a], dims=(100, 90))[1], [a])


class Patch(unittest.TestCase):
    def test_field_seeing(self):
        root = Path(__file__).resolve().parents[2] / "common" / "v9" / "code" / "s2_process.py"
        source = patch(root.read_text())
        self.assertIn("FIELD_FWHM = json.load", source)
        self.assertIn("fwhms = FIELD_FWHM.get(key, [])", source)
        self.assertIn("if not psis:", source)
        self.assertIn("nn = FIELD_NIGHTS.get(band, 0)", source)
        self.assertIn("not (np.isfinite(s) and s > 0)", source)
        with self.assertRaises(ValueError):
            patch(source)


class BlockWindows(unittest.TestCase):
    def test_boundaries_and_reordered_nights(self):
        for w in (29, 512, 513, 1639):
            data = np.arange(3*7*w, dtype=np.float32).reshape(3, 7, w)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "cube.npy"
                np.save(path, np.stack(list(Planes(data))))
                cube = np.load(path, mmap_mode="r")
                for x in (slice(0, w), slice(w-2, w), slice(w//3, 2*w//3)):
                    out = np.zeros((4, 6, x.stop-x.start), np.float32)
                    with path.open("rb", buffering=0) as f:
                        copy_rows(cube, f, out[:, 2:5], [2, 0, 3], slice(1, 4), x)
                    expected = np.zeros_like(out)
                    expected[[2, 0, 3], 2:5] = data[:, 1:4, x]
                    self.assertEqual(out.tobytes(), expected.tobytes())

    def test_a_tile_is_joined_from_strips(self):
        import v20_stream

        rng = np.random.default_rng(20261219)
        x_lo, x_hi, y_lo, y_hi = 174, 1091, 2, 17
        layer = SimpleNamespace(windows={"tile": ((x_lo, x_hi, y_lo, y_hi), (.125, -.25))})
        nights = [58301, 58302, 58303]
        psi = np.zeros((3, 20, 1300), np.float32)
        phi = np.zeros_like(psi)
        times = {}
        built = []
        with tempfile.TemporaryDirectory() as folder:
            for i, (core, rect, mjd) in enumerate([
                ((0, 6), (5, 1130, 0, 8), [58301.9, 58303.8]),
                ((6, 8), (0, 1200, 5, 9), []),
                ((8, 16), (32, 1100, 6, 18), [58301.8, 58302.9, 58303.9]),
                ((16, 20), (101, 1300, 14, 20), [58302.8]),
            ]):
                x0, x1, y0, y1 = rect
                shape = len(mjd), y1-y0, x1-x0
                p, f = rng.standard_normal(shape, np.float32), rng.random(shape, np.float32)
                path = None
                if mjd:
                    path = Path(folder) / f"{i}.npz"
                    rows = slice(core[0]-y0, core[1]-y0)
                    v20_stream.save_maps(path, mjd=mjd, nx=shape[2], ny=shape[1], pix=.5, ref=0,
                                         psi=Planes(p[:, rows]), phi=Planes(f[:, rows]))
                    for k, t in enumerate(mjd):
                        night = nights.index(int(t - 0.625))
                        psi[night, core[0]:core[1], x0:x1] = p[k, rows]
                        phi[night, core[0]:core[1], x0:x1] = f[k, rows]
                        used = min(core[1], y_hi) - max(core[0], y_lo)
                        times.setdefault(night, []).append((t, used))
                built.append(dict(core=core, rect=rect, mjd=np.array(mjd), path=path))
            mjd, got_psi, got_phi, info = assemble("tile", layer, built)
            np.testing.assert_array_equal(got_psi, psi[:, y_lo:y_hi, x_lo:x_hi])
            np.testing.assert_array_equal(got_phi, phi[:, y_lo:y_hi, x_lo:x_hi])
            buffers = (np.full_like(got_psi, np.nan), np.full_like(got_phi, np.nan))
            _, p, f, _ = assemble("tile", layer, built, dest=buffers)
            self.assertIs(p, buffers[0])
            self.assertIs(f, buffers[1])
            np.testing.assert_array_equal(p, got_psi)
            np.testing.assert_array_equal(f, got_phi)
            expected = [sum(t*w for t, w in times[k]) / sum(w for _, w in times[k]) for k in range(3)]
            np.testing.assert_allclose(mjd, expected, rtol=0, atol=1e-9)
            self.assertEqual((info["nights"], info["strips"], info["empty_rows"], info["origin"]), (3, 4, 2, [.125, -.25]))
            with self.assertRaises(ValueError):
                assemble("tile", layer, built[:1] + built[2:])

    def test_trim_after_filtering(self):
        planes = np.arange(2*80*513, dtype=np.float32).reshape(2, 80, 513)
        for trim in [(32, 32), (2, 32), (32, 2), (0, 32), (32, 0)]:
            for i, blocks_i in enumerate(Planes(planes, trim)):
                self.assertEqual(blocks_i.shape, (2, 80-sum(trim), 512))
                np.testing.assert_array_equal(np.hstack(blocks_i)[:, :513], planes[i, trim[0]:80-trim[1]])


if __name__ == "__main__":
    unittest.main()
