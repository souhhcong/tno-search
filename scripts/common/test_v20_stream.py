"""Exact map and row decoding checks on synthetic inputs."""
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

import test_v10_decode
import v20_decode
import v20_stream


class DecodeFour(test_v10_decode.DecodeTests):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.decoder = v20_decode.Decoder()

    def test_partial_blocks_and_rows(self):
        image, mask = self.pair()
        reference = test_v10_decode.reference(image, mask)
        _, decode = self.decoder.open(image, mask)
        for x0, x1, y0, y1 in [(2, 47, 9, 34), (1, 2046, 1, 40), (20, 32, 0, 4), (0, 1, 1, 2)]:
            out = np.empty((y1-y0, x1-x0), np.float32)
            self.assertTrue(decode((x0, x1, y0, y1), out.ctypes.data))
            self.same(out, reference[y0:y1, x0:x1])


class StreamTests(unittest.TestCase):
    def test_stored_members(self):
        data = np.random.default_rng(39).normal(size=(2, 3, 29, 71)).astype("f")
        data[:, :, 3] = np.nan
        data[:, :, 5] = -0.
        meta = dict(mjd=np.arange(3, dtype=float), nx=71, ny=29, ref=1234., pix=.5)
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a.npz", Path(tmp)/"b.npz"
            np.savez(a, psi=data[0], phi=data[1], **meta)
            v20_stream.save_maps(b, psi=list(data[0]), phi=list(data[1]), **meta)
            with zipfile.ZipFile(a) as ref, zipfile.ZipFile(b) as got:
                self.assertEqual(sorted(ref.namelist()), sorted(got.namelist()))
                for name in ref.namelist():
                    self.assertEqual(ref.read(name), got.read(name))

    def test_failed_write_does_not_replace_map(self):
        plane = np.zeros((2, 3), np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.npz"
            path.write_bytes(b"previous")
            with self.assertRaises(ValueError):
                v20_stream.save_maps(path, mjd=np.arange(2), psi=[plane, plane.T], phi=[plane, plane])
            self.assertEqual(path.read_bytes(), b"previous")


if __name__ == "__main__":
    unittest.main()
