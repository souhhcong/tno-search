"""Masked marks are measured where the light is, and a worker reads only what it needs for them."""
import hashlib
import io
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/common"), str(ROOT / "scripts/south")]
import fits_stream  # noqa: E402
import marks as K  # noqa: E402
import marks_modal as W  # noqa: E402

KEY = "c4d_170101_000000"
WIDTH = 1.8         # pixels, sigma of a star
BODY = 150.3, 210.6


def chip(name: str, moving: bool) -> tuple[fits.CompImageHDU, fits.CompImageHDU]:
    """A chip of noise and stars, and its mask; with one body and one cosmic ray masked as seen once."""
    rng = np.random.default_rng(5)
    image, mask = rng.normal(100, 5, (400, 300)), np.zeros((400, 300), np.int32)
    y, x = np.mgrid[:400, :300]
    places = [(60.0, 60.0), (240.0, 90.0), (70.0, 330.0)] + [BODY] * moving
    for a, b in places:
        image += 1000 * np.exp(-((x - a) ** 2 + (y - b) ** 2) / 2 / WIDTH ** 2)
    if moving:
        mask[np.hypot(x - BODY[0], y - BODY[1]) < 5] = K.TRANSIENT
        image[300:303, 200:206] += 900
        mask[300:303, 200:206] = K.TRANSIENT
        mask[20:22, 10:200] = K.TRANSIENT           # a trail
        mask[100, 100] = K.TRANSIENT                # too small
        mask[250:260, 20:30] = 1                    # another reason
    head = fits.Header(dict(FWHM=WIDTH * 2.35482, MAGZERO=30.0, SATURATE=40000.0, CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=259.0, CRVAL2=-39.0,
                            CRPIX1=150.0, CRPIX2=200.0, CD1_1=-7.3e-5, CD1_2=0.0, CD2_1=0.0, CD2_2=7.3e-5))
    return fits.CompImageHDU(image.astype("f4"), head, name=name), fits.CompImageHDU(mask, name=name)


def file_of(hdus: list, version: str = "V5.5.1") -> bytes:
    out = io.BytesIO()
    fits.HDUList([fits.PrimaryHDU(header=fits.Header(dict(PLVER=version))), *hdus]).writeto(out, checksum=True)
    return out.getvalue()


class Marks(unittest.TestCase):
    def setUp(self):
        picture, mask = chip("N1", True)
        self.row, self.found = K.chip_sources(picture.data, mask.data, picture.header, "N1")

    def test_body_is_measured_where_it_is(self):
        body = self.found[~self.found["star"]][0]
        self.assertLess(np.hypot(body["x"] - BODY[0], body["y"] - BODY[1]), 0.05)
        self.assertAlmostEqual(body["flux"] / (1000 * 2 * np.pi * WIDTH ** 2), 1, delta=0.02)
        self.assertAlmostEqual(body["wide"], 1, delta=0.05)
        self.assertAlmostEqual(body["long"], 1, delta=0.05)
        self.assertEqual(body["bad"], 0)
        self.assertAlmostEqual(body["dec"], -39.0 + (BODY[1] - 199) * 7.3e-5, places=5)

    def test_trails_and_specks_are_left_out(self):
        self.assertEqual((self.row["marks"][0], (~self.found["star"]).sum()), (2, 2))
        ray = self.found[~self.found["star"]][1]
        self.assertLess(ray["wide"], 0.8)

    def test_the_body_is_starlike_and_the_cosmic_ray_is_not(self):
        from scripts.south.mark_results import starlike
        marks = pd.DataFrame(self.found[~self.found["star"]])
        self.assertEqual(starlike(marks).tolist(), [True, False])

    def test_stars_come_along(self):
        at = {(round(s["x"]), round(s["y"])) for s in self.found[self.found["star"]]}
        self.assertEqual(at, {(60, 60), (240, 90), (70, 330)})

    def test_marks_are_the_transients_of_a_mask(self):
        mask = np.zeros((60, 60), int)
        mask[10:15, 20:25] = K.TRANSIENT
        mask[30:35, 30:35] = 1
        mask[50, 50] = K.TRANSIENT
        self.assertEqual(K.marks(mask).tolist(), [[22, 12, 25, 5, 5]])
        self.assertEqual(K.marks(mask * 0).shape, (0, 5))

    def test_old_masks_are_sums_of_flags(self):
        codes = np.array([[0, 7, 128, 133, 5, 641]], np.int32)
        with tempfile.TemporaryDirectory() as d:
            for version, wanted in (("V3.1.1", [0, 1, 7, 7, 5, 7]), ("V3.5.2", codes[0].tolist()), ("V4.8.2a", codes[0].tolist())):
                path = Path(d) / "mask.fits"
                path.write_bytes(file_of([fits.CompImageHDU(codes, name="N1")], version))
                self.assertEqual(K.read_mask(path)[0].tolist(), wanted)

    def test_mark_at_the_edge(self):
        image, mask = np.full((100, 100), 10.0), np.zeros((100, 100), int)
        image += np.random.default_rng(1).normal(0, 1, image.shape)
        out = K.measured(image, mask, np.array([[0.0, 0.0], [99.0, 50.0]]), WIDTH)
        self.assertTrue(np.isfinite(out["snr"]).all())


class Archive(BaseHTTPRequestHandler):
    """Answers like the NOIRLab archive from `files`, md5 -> list of HDUs' bytes, and notes what was asked."""
    files, asked = {}, []

    def do_GET(self):
        path, _, query = self.path.partition("?")
        self.asked.append(self.path)
        kind, md5 = path.strip("/").split("/")[1:]
        if kind == "header":
            with fits.open(io.BytesIO(self.files[md5])) as f:
                body = json.dumps([dict(EXPNUM=1)] + [dict(EXTNAME=h.name) for h in f[1:]]).encode()
        elif query.startswith("hdus="):
            with fits.open(io.BytesIO(self.files[md5]), disable_image_compression=True) as f:
                body = self.files[md5][:f.fileinfo(1)["hdrLoc"]]
                for i in map(int, query[5:].split(",")):
                    at = f.fileinfo(i)
                    body += self.files[md5][at["hdrLoc"]:at["datLoc"] + at["datSpan"]]
        else:
            body = self.files[md5]
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


class PlainContext:
    def wrap_socket(self, raw, server_hostname):
        return raw


class Job(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Archive)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        connect = W.M.socket.create_connection
        self.enterContext(mock.patch.object(W.M.socket, "create_connection", lambda _, timeout: connect(self.server.server_address, timeout)))
        self.enterContext(mock.patch.object(W.M, "PARTS", self.folder / "parts"))

    def job(self, moving: dict[str, bool]) -> list:
        """A job for an exposure whose chips have marks or not; its files go to the stand-in archive."""
        pairs = [chip(name, m) for name, m in moving.items()]
        picture, mask = file_of([p[0] for p in pairs]), file_of([p[1] for p in pairs])
        sums = [hashlib.md5(x).hexdigest() for x in (picture, mask)]
        Archive.files, Archive.asked = dict(zip(sums, (picture, mask))), []
        return [KEY, "marks", sums[0], len(picture) + 10 ** 8, [*moving, "N31"], sums[1], len(mask)]

    def result(self, job: list) -> dict:
        bundle, index, read = W.measured(job, "ip", PlainContext(), vars(fits_stream))
        self.assertGreater(read, 0)
        out = self.folder / "out"
        out.mkdir()
        W.M.unpack(bundle, index, out)
        self.assertEqual([p.name for p in out.iterdir()], [f"{KEY}_marks.npz"])
        self.assertEqual(list((self.folder / "parts").rglob("*.fits")), [])
        return dict(np.load(out / f"{KEY}_marks.npz"))

    def test_only_pictures_of_marked_chips_are_read(self):
        job = W.validate([self.job(dict(N1=False, N2=True, N3=False))])[0]
        got = self.result(job)
        self.assertEqual([a.split("/")[-1] for a in Archive.asked], ["?format=json", "", "?hdus=2"])
        self.assertEqual(got["chips"]["chip"].tolist(), ["N1", "N2", "N3"])
        self.assertEqual(got["chips"]["marks"].tolist(), [0, 2, 0])
        self.assertEqual(set(got["sources"]["chip"]), {"N2"})
        body = got["sources"][0]
        self.assertLess(np.hypot(body["x"] - BODY[0], body["y"] - BODY[1]), 0.05)

    def test_no_picture_without_marks(self):
        got = self.result(self.job(dict(N1=False)))
        self.assertEqual(len(Archive.asked), 2)
        self.assertEqual((len(got["chips"]), len(got["sources"])), (1, 0))

    def test_a_damaged_mask_is_refused(self):
        job = self.job(dict(N1=True))
        Archive.files[job[5]] = Archive.files[job[5]][:-2880] + bytes(2880)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            W.measured(job, "ip", PlainContext(), vars(fits_stream))

    def test_most_that_is_read(self):
        size = 600_000_000
        few, many = ([KEY, "marks", "a" * 32, size, [f"N{i}" for i in range(1, n + 1)], "b" * 32, 1000] for n in (10, 31))
        self.assertEqual([W.most_read(few), W.most_read(many)], [100_001_000, size + 1000])

    def test_bad_jobs_are_refused(self):
        job = self.job(dict(N1=True))
        for bad in ([*job[:1], "img", *job[2:]], [*job[:5], "x", job[6]], ["../x", *job[1:]], [*job[:4], ["../N1"], *job[5:]]):
            with self.assertRaises(ValueError):
                W.validate([bad])


class ChipNames(unittest.TestCase):
    def test_numbers_and_places(self):
        from scripts.south import mark_jobs as J
        names = J.chip_names()
        self.assertEqual([names[n] for n in (1, 7, 8, 18, 25, 31, 32, 44, 55, 60, 62)],
                         ["S29", "S28", "S20", "S19", "S1", "S7", "N1", "N13", "N24", "N29", "N31"])
        self.assertEqual(len(set(names.values())), 62)

    def test_a_chip_over_a_box(self):
        from scripts.south import mark_jobs as J
        corners = {f"vertex_{x}{k}": v for x, vs in (("ra", (10, 11, 11, 10)), ("dec", (0, 0, 1, 1))) for k, v in enumerate(vs, 1)}
        area = mock.Mock(boxes=((10.5, 12.0, 0.5, 2.0), (30.0, 31.0, 0.0, 1.0)))
        chips = pd.DataFrame([corners, {k: v + 5 for k, v in corners.items()}])
        self.assertEqual(J.on_boxes(chips, area).tolist(), [True, False])


if __name__ == "__main__":
    unittest.main()
