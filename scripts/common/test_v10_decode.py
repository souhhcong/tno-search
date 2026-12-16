"""Native decoder against astropy on synthetic files, with no cached data."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
import v10_process as prep
from astropy.io import fits
from v10_decode import Decoder


def reference(image, mask=None):
    with fits.open(image) as f:
        data = f[1].data.astype(np.float32)
    if mask:
        with fits.open(mask) as f:
            data[f[1].data != 0] = np.nan
    return data


def archive_layout(path):
    """Drop the empty GZIP column astropy adds, as in the DECam archive files."""
    with fits.open(path, disable_image_compression=True) as f:
        h, t = f[1].header.copy(), f[1].data
        rows = [bytes(r) for r in t["COMPRESSED_DATA"]]
        table = np.zeros(len(t), [("n", ">i4", 2), ("scale", ">f8"), ("zero", ">f8")])
        table["n"][:, 0] = [len(r) for r in rows]
        table["n"][:, 1] = np.cumsum([0, *map(len, rows[:-1])])
        table["scale"], table["zero"] = t["ZSCALE"], t["ZZERO"]
    if not all(rows):
        raise ValueError("a synthetic row was not quantized")
    heap = b"".join(rows)
    h["NAXIS1"], h["PCOUNT"], h["TFIELDS"] = 24, len(heap), 3
    for old, new in ((3, 2), (4, 3)):
        for k in ("TTYPE", "TFORM"):
            h[f"{k}{new}"] = h[f"{k}{old}"]
    del h["TTYPE4"], h["TFORM4"]
    body = table.tobytes() + heap
    primary = fits.PrimaryHDU().header.tostring().encode()
    path.write_bytes(
        primary + h.tostring().encode() + body + bytes(-len(body) % 2880)
    )
    return path


class DecodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decoder = Decoder()
        rng = np.random.default_rng(7)
        a = rng.normal(500, 12, (40, 2046)).astype(np.float32)
        a[5] = 100
        a[6, ::7] += 3e6
        a[7] *= np.linspace(1, 4000, 2046)
        a[:, 900:940] = 0
        m = np.zeros(a.shape, np.int32)
        m[1] = 1
        m[2, ::2] = 4
        m[3, 100:1900] = 5000
        m[4] = rng.integers(0, 9, 2046)
        m[8:20][rng.random((12, 2046)) < 0.02] = 128
        m[21, [0, -1]] = 7
        cls.image, cls.mask = a, m

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write(self, name, data, **kw):
        path = self.dir / name
        kw = dict(tile_shape=(1, data.shape[1])) | kw
        fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(data, **kw)]).writeto(path)
        return path

    def pair(self, seed=1):
        return (
            archive_layout(
                self.write(
                    f"image{seed}.fits",
                    self.image,
                    compression_type="RICE_1",
                    quantize_method=1,
                    dither_seed=seed,
                )
            ),
            self.write(f"mask{seed}.fits", self.mask, compression_type="PLIO_1"),
        )

    def same(self, a, b):
        self.assertIsNotNone(a)
        np.testing.assert_array_equal(a.view("u4"), b.view("u4"))

    def test_matches_astropy(self):
        for seed in (1, 4321, 9990):
            image, mask = self.pair(seed)
            self.same(self.decoder.read(image, mask), reference(image, mask))
            self.same(self.decoder.read(image), reference(image))
            self.same(
                self.decoder.read(image, self.dir / "missing"), reference(image)
            )

    def test_other_layouts_decline(self):
        image, _ = self.pair()
        a, m = self.image, self.mask
        for name, data, kw in [
            ("extra", a, dict(compression_type="RICE_1", quantize_method=1)),
            ("gzip", a, dict(compression_type="GZIP_1")),
            ("dither2", a, dict(compression_type="RICE_1", quantize_method=2)),
            ("tiles", a, dict(compression_type="RICE_1", tile_shape=(4, 2046))),
            ("integer", m, dict(compression_type="RICE_1")),
        ]:
            path = self.write(name, data, **kw)
            self.assertIsNone(self.decoder.read(path), name)
        small = self.write("small", m[:20], compression_type="PLIO_1")
        self.assertIsNone(self.decoder.read(image, small))
        plain = self.dir / "plain"
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(a)]).writeto(plain)
        self.assertIsNone(self.decoder.read(plain))

    def test_damaged_files_never_crash(self):
        image, mask = [p.read_bytes() for p in self.pair()]
        rng = np.random.default_rng(3)
        a, b = self.dir / "a", self.dir / "b"
        for cut in (0, 100, 2880, 9000, len(image) // 2):
            a.write_bytes(image[:cut])
            self.assertIsNone(self.decoder.read(a))
        for _ in range(300):
            for path, good in ((a, image), (b, mask)):
                bad = bytearray(good)
                for at in rng.integers(2880, len(bad), 20):
                    bad[at] = rng.integers(256)
                path.write_bytes(bad)
            out = self.decoder.read(a, b)
            self.assertTrue(out is None or out.shape == self.image.shape)

    def test_selection_and_fallback(self):
        self.assertIsNone(prep.select_decoder("astropy"))
        with self.assertRaises(ValueError):
            prep.select_decoder("unknown")
        self.assertIsNone(prep.Preparation().read("image", "mask"))
        with patch(
            "v10_decode.subprocess.run",
            side_effect=subprocess.CalledProcessError(1, "cc"),
        ):
            self.assertIsNone(prep.select_decoder("auto"))
            with self.assertRaises(subprocess.CalledProcessError):
                prep.select_decoder("native")


if __name__ == "__main__":
    unittest.main()
