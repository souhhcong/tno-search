"""Small CPU fixtures for the scratch layout and full v22 window assembly."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

import v22_blocks as blocks


class BlockWindows(unittest.TestCase):
    def test_boundaries_and_reordered_nights(self):
        for w in (29, 512, 513, 1639):
            data = np.arange(3*7*w, dtype=np.float32).reshape(3, 7, w)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "cube.npy"
                np.save(path, np.stack(list(blocks.Planes(data))))
                cube = np.load(path, mmap_mode="r")
                for x in (slice(0, w), slice(w-2, w), slice(w//3, 2*w//3)):
                    out = np.zeros((4, 6, x.stop-x.start), np.float32)
                    with path.open("rb", buffering=0) as f:
                        blocks.copy_rows(cube, f, out[:, 2:5], [2, 0, 3], slice(1, 4), x)
                    expected = np.zeros_like(out)
                    expected[[2, 0, 3], 2:5] = data[:, 1:4, x]
                    self.assertEqual(out.tobytes(), expected.tobytes())

    def test_v22_byte_equivalence(self):
        import v20_stream
        from v22_field import assemble

        rng = np.random.default_rng(20261219)
        layer = SimpleNamespace(windows={"tile": ((174, 1091, 2, 17), (.125, -.25))})
        ref, test = [], []
        with tempfile.TemporaryDirectory() as folder:
            for i, (core, rect, mjd) in enumerate([
                ((0, 6), (5, 1130, 0, 8), [58301.9, 58303.8]),
                ((6, 8), (0, 1200, 5, 9), []),
                ((8, 16), (32, 1100, 6, 18), [58301.8, 58302.9, 58303.9]),
                ((16, 20), (101, 1300, 14, 20), [58302.8]),
            ]):
                x0, x1, y0, y1 = rect
                shape = len(mjd), y1-y0, x1-x0
                p = rng.standard_normal(shape, dtype=np.float32)
                q = rng.random(shape, dtype=np.float32)
                def packed(images):
                    return blocks.Planes(images[:, core[0]-y0:core[1]-y0])

                for target, wrap in ((ref, lambda x: x), (test, packed)):
                    path = None
                    if mjd:
                        path = Path(folder) / f"{i}_{target is test}.npz"
                        v20_stream.save_maps(path, mjd=mjd, nx=shape[2], ny=shape[1], pix=.5, ref=0,
                                             psi=wrap(p), phi=wrap(q))
                    target.append(dict(core=core, rect=rect, mjd=np.array(mjd), path=path))
            wanted = assemble("tile", layer, ref)
            actual = blocks.assemble("tile", layer, test)
            for a, b in zip(wanted[:3], actual[:3], strict=True):
                self.assertEqual(a.shape, b.shape)
                self.assertEqual(a.tobytes(), b.tobytes())
            self.assertEqual(wanted[3], actual[3])
            with self.assertRaises(ValueError):
                blocks.assemble("tile", layer, test[:1] + test[2:])

    def test_trim_after_filtering(self):
        planes = np.arange(2*80*513, dtype=np.float32).reshape(2, 80, 513)
        for trim in [(32, 32), (2, 32), (32, 2), (0, 32), (32, 0)]:
            for i, blocks_i in enumerate(blocks.Planes(planes, trim)):
                self.assertEqual(blocks_i.shape, (2, 80-sum(trim), 512))
                np.testing.assert_array_equal(np.hstack(blocks_i)[:, :513], planes[i, trim[0]:80-trim[1]])


if __name__ == "__main__":
    unittest.main()
