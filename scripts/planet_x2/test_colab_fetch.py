"""Tests for the Colab fetch (colab_worker.py, colab_fetch.py) on synthetic files: no network, no Drive."""
import base64
import gzip
import hashlib
import io
import json
import sys
import tarfile
import tempfile
import threading
import time
import shutil
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
import colab_fetch as CF  # noqa: E402
import colab_worker as W  # noqa: E402
import drive_bundles  # noqa: E402


def exposure(centres, ra0=200.0, dec0=-10.0, checksum=False):
    """A small multi-extension compressed FITS file, one CCD per (name, dra, ddec) offset in degrees; with
    checksum=True every HDU carries CHECKSUM and DATASUM, as DECam files do."""
    hdus = [fits.PrimaryHDU(header=fits.Header([("MJD-OBS", 57000.1), ("FILTER", "VR")]))]
    rng = np.random.default_rng(3)
    for name, dra, ddec in centres:
        h = fits.Header()
        for k, v in dict(CTYPE1="RA---TPV", CTYPE2="DEC--TPV", CRVAL1=ra0 + dra, CRVAL2=dec0 + ddec, CRPIX1=16.5,
                         CRPIX2=32.5, CD1_1=-7.3e-5, CD1_2=0.0, CD2_1=0.0, CD2_2=7.3e-5).items():
            h[k] = v
        hdus.append(fits.CompImageHDU(rng.integers(0, 1000, (64, 32), dtype=np.int32), header=h, name=name))
    buf = io.BytesIO()
    fits.HDUList(hdus).writeto(buf, checksum=checksum)
    return buf.getvalue()


def corrupt(data, where):
    """Flip one byte: in the data of extension where (a name), or the FILTER value in the primary header."""
    with fits.open(io.BytesIO(data), disable_image_compression=True) as h:
        loc = data.index(b"'VR") + 2 if where == "PRIMARY" else h.fileinfo(h.index_of(where))["datLoc"] + 100
    out = bytearray(data)
    out[loc] ^= 0x01
    return bytes(out)


def chunks(data, n=7000):
    return (data[i:i + n] for i in range(0, len(data), n))


def extension_bytes(data):
    """{EXTNAME: primary bytes + that extension's raw bytes}, as field_search.py saves them."""
    with fits.open(io.BytesIO(data), disable_image_compression=True) as h:
        primary = data[:h.fileinfo(1)["hdrLoc"]]
        out = {}
        for i, x in enumerate(h[1:], 1):
            info = h.fileinfo(i)
            out[x.name] = primary + data[info["hdrLoc"]:info["datLoc"] + info["datSpan"]]
    return out


class Streaming(unittest.TestCase):
    def test_keeps_ccds_near_the_field_byte_for_byte(self):
        data = exposure([("S1", 0.0, 0.0), ("N4", 0.0, 1.5), ("S12", 0.9, 0.0)])
        md5 = hashlib.md5(data).hexdigest()
        with tempfile.TemporaryDirectory() as d:
            kept, report = W.stream_keep(chunks(data), md5, W.near(200.0, -10.0, 1.28),
                                         lambda e: Path(d) / f"k_{e}_img.fits")
            self.assertEqual((kept, report), (["S1", "S12"], None))   # N4 is 1.5 deg away; S12 is 0.89 deg away
            want = extension_bytes(data)
            for e in kept:
                self.assertEqual((Path(d) / f"k_{e}_img.fits").read_bytes(), want[e])
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["k_S12_img.fits", "k_S1_img.fits"])

    def test_datasum_matches_astropy(self):
        data = exposure([("S1", 0.0, 0.0), ("S2", 0.1, 0.0)], checksum=True)
        with fits.open(io.BytesIO(data), disable_image_compression=True) as h:
            for i in (1, 2):
                info = h.fileinfo(i)
                hdr = data[info["hdrLoc"]:info["datLoc"]]
                span = info["datSpan"]
                got = W.Reader(chunks(data[info["datLoc"]:info["datLoc"] + span], 7)).copy_summed(span)
                self.assertEqual(got, W.datasum(hdr))
                self.assertEqual(got, int(h[i].header["DATASUM"]))

    def test_same_wrong_bytes_twice_keep_ccds_that_pass_datasum(self):
        good = exposure([("S1", 0.0, 0.0), ("S2", 0.1, 0.0), ("S3", 0.2, 0.0)], checksum=True)
        bad = corrupt(good, "S2")
        md5, served = hashlib.md5(good).hexdigest(), hashlib.md5(bad).hexdigest()
        with tempfile.TemporaryDirectory() as d:
            path = lambda e: Path(d) / f"{e}.fits"
            with self.assertRaises(W.Mismatch):                                  # first time: just a wrong MD5
                W.stream_keep(chunks(bad), md5, lambda e, h: True, path)
            self.assertEqual(list(Path(d).iterdir()), [])
            kept, report = W.stream_keep(chunks(bad), md5, lambda e, h: e != "S1", path, salvage_md5=served)
            self.assertEqual((kept, report), (["S3"], dict(md5=served, dropped=["S2"], bad=["S2"])))
            self.assertEqual(path("S3").read_bytes(), extension_bytes(good)["S3"])
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["S3.fits"])

    def test_wrong_header_bytes_are_damaged(self):
        good = exposure([("S1", 0.0, 0.0), ("S2", 0.1, 0.0)], checksum=True)
        bad = corrupt(good, "PRIMARY")
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(W.Damaged):                                   # no extension can be blamed
                W.stream_keep(chunks(bad), hashlib.md5(good).hexdigest(), lambda e, h: True,
                              lambda e: Path(d) / f"{e}.fits", salvage_md5=hashlib.md5(bad).hexdigest())
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_matching_md5_still_drops_a_ccd_failing_datasum(self):
        bad = corrupt(exposure([("S1", 0.0, 0.0), ("S2", 0.1, 0.0)], checksum=True), "S1")
        with tempfile.TemporaryDirectory() as d:
            kept, report = W.stream_keep(chunks(bad), hashlib.md5(bad).hexdigest(), lambda e, h: True,
                                         lambda e: Path(d) / f"{e}.fits")
        self.assertEqual((kept, report), (["S2"], dict(md5=None, dropped=["S1"], bad=["S1"])))

    def test_retrieve_salvages_on_the_second_identical_wrong_copy(self):
        good = exposure([("S1", 0.0, 0.0), ("S2", 0.1, 0.0)], checksum=True)
        md5 = hashlib.md5(good).hexdigest()
        FakeSession.blobs[md5] = corrupt(good, "S1")
        before = len(W.RETRIES)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(W.time, "sleep", lambda s: None):
            kept, report = W.retrieve(FakeSession(), md5, lambda e, h: True, lambda e: Path(d) / f"{e}.fits")
        self.assertEqual((kept, report["dropped"], len(W.RETRIES) - before), (["S2"], ["S1"], 1))

    def test_wrong_md5_leaves_nothing(self):
        data = exposure([("S1", 0.0, 0.0)])
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                W.stream_keep(chunks(data), "0" * 32, lambda e, h: True, lambda e: Path(d) / f"{e}.fits")
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_truncated_stream_raises(self):
        data = exposure([("S1", 0.0, 0.0), ("S2", 0.1, 0.0)])
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                W.stream_keep(chunks(data[:-5000]), hashlib.md5(data).hexdigest(), lambda e, h: True,
                              lambda e: Path(d) / f"{e}.fits")
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_ccd_centre_matches_full_wcs(self):
        data = exposure([("S1", 0.4, -0.3)])
        with fits.open(io.BytesIO(data), disable_image_compression=True) as h:
            raw = data[h.fileinfo(1)["hdrLoc"]:h.fileinfo(1)["datLoc"]]
        with fits.open(io.BytesIO(data)) as h:
            ra, dec = WCS(h[1].header).all_pix2world([[16.5, 32.5]], 1)[0]
        got = W.ccd_centre(raw)
        self.assertAlmostEqual(got[0], ra, places=6)
        self.assertAlmostEqual(got[1], dec, places=6)


class Records(unittest.TestCase):
    def test_choose_takes_latest_version_and_its_mask(self):
        img = [dict(archive_filename=f"/x/c4d_150101_010101_ooi_VR_{v}.fits.fz", md5sum=v) for v in ("a1", "v1")]
        img.append(dict(archive_filename="/x/c4d_150101_020202_ooi_r_v1.fits.fz", md5sum="b"))
        dq = [dict(archive_filename="/x/c4d_150101_010101_ood_VR_v1.fits.fz", md5sum="m1"),
              dict(archive_filename="/x/c4d_150101_010101_ood_VR_a1.fits.fz", md5sum="m0")]
        out, gone, nomask = W.choose(img, dq, ["c4d_150101_010101", "c4d_150101_020202", "c4d_150101_030303"])
        self.assertEqual({k: (a["md5sum"], b["md5sum"]) for k, (a, b) in out.items()}, {"c4d_150101_010101": ("v1", "m1")})
        self.assertEqual(gone, ["c4d_150101_030303"])
        self.assertEqual(nomask, ["c4d_150101_020202"])

    def test_find_splits_at_ra_zero(self):
        class Session:
            def __init__(self):
                self.spans = []

            def post(self, url, json, timeout):
                self.spans.append(json["search"][3][1:])
                return self

            def raise_for_status(self):
                pass

            def json(self):
                return [{}]
        s = Session()
        W.find(s, "image", 0.5, 0.0, 1.0)
        self.assertEqual([(round(a, 3), round(b, 3)) for a, b in s.spans], [(0, 1.5), (359.5, 360)])


class Bundles(unittest.TestCase):
    def test_bundles_match_drive_bundles(self):
        rel = "data/planet_x2/fields/f217-01/raw/s2015_1"
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / rel
            folder.mkdir(parents=True)
            for k in ("c4d_150101_010101", "c4d_150102_010101"):
                for e in ("S1", "N4"):
                    for kind in ("img", "dqm"):
                        (folder / f"{k}_{e}_{kind}.fits").write_bytes(f"{k}{e}{kind}".encode() * 100)
            got = list(W.bundles(folder, rel, Path(d) / "tars"))
            self.assertEqual([g[0] for g in got], ["planet_x2/fields/f217-01/raw/s2015_1/N4.tar",
                                                   "planet_x2/fields/f217-01/raw/s2015_1/S1.tar"])
            for path, tar_path, man in got:
                files = sorted(man["files"])
                for f in files:                                     # the cache finds each file in this bundle
                    folder_, ccd = drive_bundles.bundle_key(f)
                    self.assertEqual(f"{folder_.removeprefix('data/')}/{ccd}.tar", path)
                ref = drive_bundles.build(Path(d), files, Path(d) / "ref" / path)
                self.assertEqual(ref["files"], man["files"])
                with tarfile.open(tar_path) as t:
                    self.assertEqual(sorted(t.getnames()), files)
                self.assertTrue(CF.accept(path, man, (man["bytes"], man["md5"])))

    def test_accept_rejects(self):
        man = dict(bytes=10, md5="a" * 32, files={"data/planet_x2/fields/f1/raw/s1/c4d_150101_010101_S1_img.fits": "x"})
        path = "planet_x2/fields/f1/raw/s1/S1.tar"
        self.assertTrue(CF.accept(path, man, (10, "a" * 32)))
        self.assertFalse(CF.accept(path, man, (11, "a" * 32)))            # size differs on Drive
        self.assertFalse(CF.accept(path, man, None))                      # not on Drive
        self.assertFalse(CF.accept("planet_x2/fields/f1/raw/s1/N4.tar", man, (10, "a" * 32)))   # wrong CCD
        self.assertFalse(CF.accept("field_runs/x3/raw/S1.tar", man, (10, "a" * 32)))          # outside the new tree
        self.assertFalse(CF.accept(path, dict(man, extra=1), (10, "a" * 32)))

    def test_to_fetch(self):
        with tempfile.TemporaryDirectory() as d:
            local = Path(d)
            for ccd, md5 in (("S1", "a" * 32), ("S2", "b" * 32)):
                man = local / f"planet_x2/fields/f1/raw/s1/{ccd}.tar.json"
                man.parent.mkdir(parents=True, exist_ok=True)
                man.write_text(json.dumps(dict(bytes=10, md5=md5, files={})))
            listing = {f"planet_x2/fields/f1/raw/s1/{c}.tar": (10, "a" * 32) for c in ("S1", "S2", "S3")}
            got = CF.to_fetch(["f1/raw/s1/S3.tar.json", "f1/raw/s1/S2.tar.json", "f1/raw/s1/S1.tar.json",
                               "f1/raw/s1/_done.json"], listing, local)
            self.assertEqual(got, ["f1/raw/s1/S2.tar.json",            # here, but Drive has another MD5 now
                                   "f1/raw/s1/S3.tar.json"])           # not here yet


class FakeDrive:
    def __init__(self):
        self.files, self.sent = {}, 0

    def exists(self, path):
        return path in self.files

    def upload(self, local, path):
        data = Path(local).read_bytes()
        self.files[path] = data
        self.sent += len(data)
        return {"md5Checksum": hashlib.md5(data).hexdigest(), "size": str(len(data))}

    def write_json(self, obj, path):
        self.files[path] = json.dumps(obj).encode()

    def read_json(self, path):
        return json.loads(self.files[path])


class FakeSession:
    """The archive: whole files, ?hdus= subsets (primary + listed extensions, byte for byte) and the header service."""
    blobs = {}

    def get(self, url, stream, timeout):
        path, _, query = url.partition("?")
        md5 = path.rstrip("/").rsplit("/", 1)[1]
        data = self.blobs[md5]
        if "/header/" in path:
            with fits.open(io.BytesIO(data)) as h:
                body = json.dumps([{k: v for k, v in x.header.items() if k not in ("COMMENT", "HISTORY", "")}
                                   for x in h]).encode()
        elif query.startswith("hdus="):
            idx = [int(i) for i in query[5:].split(",")]
            with fits.open(io.BytesIO(data), disable_image_compression=True) as h:
                body = data[:h.fileinfo(1)["hdrLoc"]] + b"".join(
                    data[h.fileinfo(i)["hdrLoc"]:h.fileinfo(i)["datLoc"] + h.fileinfo(i)["datSpan"]] for i in idx)
        else:
            body = data

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def raise_for_status(self):
                pass

            def json(self):
                return json.loads(body)

            def iter_content(self, n):
                return chunks(body, 5000)
        return Response()


class PerCcd(unittest.TestCase):
    def test_saves_only_kept_ccds_byte_for_byte(self):
        data = exposure([("S1", 0.0, 0.0), ("N4", 0.0, 1.5), ("S2", 0.1, 0.0)], checksum=True)
        md5 = hashlib.md5(data).hexdigest()
        FakeSession.blobs[md5] = data
        with tempfile.TemporaryDirectory() as d:
            names, report = W.retrieve_ccds(FakeSession(), md5, W.near(200.0, -10.0, 1.28), lambda e: f"{d}/{e}.fits")
            self.assertEqual((names, report), (["S1", "S2"], None))
            want = extension_bytes(data)
            for e in names:
                self.assertEqual(Path(f"{d}/{e}.fits").read_bytes(), want[e])
            self.assertFalse(Path(f"{d}/N4.fits").exists())

    def test_ccd_failing_datasum_twice_is_dropped(self):
        good = exposure([("S1", 0.0, 0.0), ("S2", 0.1, 0.0)], checksum=True)
        bad = corrupt(good, "S2")
        md5 = hashlib.md5(bad).hexdigest()
        FakeSession.blobs[md5] = bad
        with tempfile.TemporaryDirectory() as d, mock.patch.object(W.time, "sleep", lambda s: None):
            names, report = W.retrieve_ccds(FakeSession(), md5, lambda e, h: True, lambda e: f"{d}/{e}.fits")
            self.assertEqual(names, ["S1"])
            self.assertEqual(report, dict(md5=None, dropped=["S2"], bad=["S2"]))
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["S1.fits"])

    def test_missing_datasum_is_not_accepted(self):
        data = exposure([("S1", 0.0, 0.0)])
        md5 = hashlib.md5(data).hexdigest()
        FakeSession.blobs[md5] = data
        with tempfile.TemporaryDirectory() as d, mock.patch.object(W.time, "sleep", lambda s: None):
            self.assertEqual(W.retrieve_ccds(FakeSession(), md5, lambda e, h: True, lambda e: f"{d}/{e}.fits")[0], [])

    def test_folders_limit_the_chunks(self):
        plan = dict(fields=[dict(name="fX", chunks=[dict(folder="s2014_1"), dict(folder="s2015_1")])])
        self.assertEqual([c["folder"] for _, c, _ in W.chunks(plan, ["fX"], {"fX": ["s2015_1"]})], ["s2015_1"])
        self.assertEqual(len(list(W.chunks(plan, ["fX"]))), 2)


class Run(unittest.TestCase):
    per_ccd = True

    def test_run_stores_bundles_manifests_and_resumes(self):
        keys = ["c4d_150101_010101", "c4d_150102_010101", "c4d_150301_010101"]
        images, masks = [], []
        for i, k in enumerate(keys):
            for kind, rows in (("ooi", images), ("ood", masks)):
                data = exposure([("S1", 0.01 * i, 0.0), ("N4", 0.0, 1.5)], checksum=True)
                md5 = hashlib.md5(data).hexdigest()
                FakeSession.blobs[md5] = data
                rows.append(dict(archive_filename=f"/x/{k}_{kind}_VR_v1.fits.fz", md5sum=md5))
        plan = dict(fields=[dict(name="fX", ra=200.0, dec=-10.0, keep_deg=1.28, chunks=[
            dict(folder="s2015_1", keys=keys[:2], est_gb=0.001), dict(folder="s2015_2", keys=keys[2:], est_gb=0.001)])])
        drive = FakeDrive()
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(W, "find", lambda s, prod, *a: images if prod == "image" else masks), \
                mock.patch("requests.Session", FakeSession):
            W.run(plan, ["fX"], drive, None, work=d, min_free_gb=0, per_ccd=self.per_ccd)
            sent = drive.sent
            W.run(plan, ["fX"], drive, None, work=d, min_free_gb=0, per_ccd=self.per_ccd)  # everything is there
            self.assertEqual(drive.sent, sent)
            self.assertEqual(sorted(p.name for p in Path(d).rglob("*") if p.is_file()), [])   # nothing left behind
        self.check_drive(drive.files, keys)

    def test_run_through_a_mounted_drive(self):
        keys = ["c4d_150101_010101"]
        ccds = [(f"S{i}", 0.05 * i, 0.0) for i in range(1, 8)]                  # 7 bundles, 3 uploading at once
        images, masks = [], []
        for kind, rows in (("ooi", images), ("ood", masks)):
            data = exposure(ccds, checksum=True)
            FakeSession.blobs[hashlib.md5(data).hexdigest()] = data
            rows.append(dict(archive_filename=f"/x/{keys[0]}_{kind}_VR_v1.fits.fz", md5sum=hashlib.md5(data).hexdigest()))
        plan = dict(fields=[dict(name="fX", ra=200.0, dec=-10.0, keep_deg=1.28,
                                 chunks=[dict(folder="s2015_1", keys=keys, est_gb=0.001)])])
        busy, most = [0], [0]
        real_copy = shutil.copyfile

        def slow_copy(a, b):                                                   # record how many copies overlap
            busy[0] += 1
            most[0] = max(most[0], busy[0])
            time.sleep(0.05)
            busy[0] -= 1
            return real_copy(a, b)
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as m, \
                mock.patch.object(W, "find", lambda s, prod, *a: images if prod == "image" else masks), \
                mock.patch("requests.Session", FakeSession), mock.patch.object(W.shutil, "copyfile", slow_copy):
            with self.assertRaises(RuntimeError):
                W.MountedDrive(f"{m}/tno-search", google_md5=False)          # not mounted: stop
            (Path(m) / "tno-search").mkdir()
            drive = W.MountedDrive(f"{m}/tno-search", google_md5=False)
            W.run(plan, ["fX"], drive, None, work=d, uploads=3, min_free_gb=0)
            files = {p.relative_to(Path(m) / "tno-search").as_posix(): p.read_bytes()
                     for p in (Path(m) / "tno-search").rglob("*") if p.is_file()}
            self.assertFalse(list((Path(d) / "tars").rglob("*.tar")))            # every tar deleted after upload
        self.assertEqual(most[0], 3)
        self.assertFalse([k for k in files if k.endswith(".part")])
        raw = "planet_x2/fields/fX/raw/s2015_1"
        tars = sorted(k for k in files if k.endswith(".tar"))
        self.assertEqual(tars, [f"{raw}/S{i}.tar" for i in range(1, 8)])
        self.assertEqual(drive.sent, sum(len(files[k]) for k in tars))
        for k in tars:
            man = json.loads(files[f"_manifests/{k}.json"])
            self.assertEqual((man["md5"], man["bytes"]), (hashlib.md5(files[k]).hexdigest(), len(files[k])))
        done = json.loads(files[f"_manifests/{raw}/_done.json"])
        self.assertEqual((done["bundles"], done["retries"]), (tars, 0))

    def _two_chunk_plan(self):
        keys = ["c4d_150101_010101", "c4d_150301_010101"]
        images, masks = [], []
        for i, k in enumerate(keys):
            for kind, rows in (("ooi", images), ("ood", masks)):
                data = exposure([("S1", 0.01 * i + (0.001 if kind == "ood" else 0), 0.0)], checksum=True)
                FakeSession.blobs[hashlib.md5(data).hexdigest()] = data
                rows.append(dict(archive_filename=f"/x/{k}_{kind}_VR_v1.fits.fz", md5sum=hashlib.md5(data).hexdigest()))
        plan = dict(fields=[dict(name="fX", ra=200.0, dec=-10.0, keep_deg=1.28, chunks=[
            dict(folder="s2015_1", keys=keys[:1], est_gb=0.001), dict(folder="s2015_2", keys=keys[1:], est_gb=0.001)])])
        return plan, images, masks

    def test_next_chunk_downloads_while_the_last_uploads(self):
        plan, images, masks = self._two_chunk_plan()
        real_fetch, before_done = W.retrieve_ccds, []
        done1 = "_manifests/planet_x2/fields/fX/raw/s2015_1/_done.json"

        class SlowDrive(FakeDrive):
            def upload(self, local, path):
                time.sleep(0.5)
                return super().upload(local, path)

        def fetch(*a, **k):
            before_done.append(done1 in drive.files)
            return real_fetch(*a, **k)
        drive = SlowDrive()
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(W, "find", lambda s, prod, *a: images if prod == "image" else masks), \
                mock.patch("requests.Session", FakeSession), mock.patch.object(W, "retrieve_ccds", fetch):
            W.run(plan, ["fX"], drive, None, work=d, min_free_gb=0, whole_sep=None)
            self.assertEqual(sorted(p.name for p in Path(d).rglob("*") if p.is_file()), [])
        self.assertEqual(len(before_done), 4)                 # image + mask of each chunk
        self.assertFalse(any(before_done[2:]))                # chunk 2 fetched before chunk 1 had finished uploading
        for folder in ("s2015_1", "s2015_2"):
            self.assertIn(f"_manifests/planet_x2/fields/fX/raw/{folder}/_done.json", drive.files)

    def test_centred_images_and_masks_come_whole_with_the_same_bundles(self):
        plan, images, masks = self._two_chunk_plan()
        calls = []
        real = {n: getattr(W, n) for n in ("retrieve", "retrieve_ccds")}

        def spy(name):
            def call(session, md5, *a, **k):
                calls.append((name, md5))
                return real[name](session, md5, *a, **k)
            return call
        out = {}
        for mode, centre in (("per_ccd", None), ("whole", (200.0, -10.0)), ("far", (200.0, -8.5))):
            imgs = [dict(r, ra_center=centre[0], dec_center=centre[1]) if centre else r for r in images]
            drive, calls[:] = FakeDrive(), []
            with tempfile.TemporaryDirectory() as d, \
                    mock.patch.object(W, "find", lambda s, prod, *a, i=imgs: i if prod == "image" else masks), \
                    mock.patch("requests.Session", FakeSession), \
                    mock.patch.object(W, "retrieve", spy("retrieve")), mock.patch.object(W, "retrieve_ccds", spy("retrieve_ccds")):
                W.run(plan, ["fX"], drive, None, work=d, min_free_gb=0, whole_sep=W.WHOLE_SEP)
            used = {md5: name for name, md5 in calls}
            out[mode] = {k: {m.name: t.extractfile(m).read() for m in t}                    # tar headers hold mtimes
                         for k, v in drive.files.items() if k.endswith(".tar")
                         for t in [tarfile.open(fileobj=io.BytesIO(v))]}
            self.assertEqual({used[m["md5sum"]] for m in masks}, {"retrieve"})                  # masks always whole
            want = "retrieve" if mode == "whole" else "retrieve_ccds"
            self.assertEqual({used[r["md5sum"]] for r in images}, {want})
        self.assertEqual(out["whole"], out["per_ccd"])                                           # same bytes on Drive
        self.assertEqual(out["far"], out["per_ccd"])

    def test_upload_failure_stops_the_run(self):
        plan, images, masks = self._two_chunk_plan()

        class BadDrive(FakeDrive):
            def upload(self, local, path):
                raise RuntimeError("quota")
        drive = BadDrive()
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(W, "find", lambda s, prod, *a: images if prod == "image" else masks), \
                mock.patch("requests.Session", FakeSession):
            with self.assertRaisesRegex(RuntimeError, "quota"):
                W.run(plan, ["fX"], drive, None, work=d, min_free_gb=0)
        self.assertFalse([k for k in drive.files if k.endswith("_done.json")])

    def test_download_failure_lets_the_upload_in_flight_finish(self):
        plan, images, masks = self._two_chunk_plan()
        real_fetch, calls = W.retrieve_ccds, [0]

        class SlowDrive(FakeDrive):
            def upload(self, local, path):
                time.sleep(0.3)
                return super().upload(local, path)

        def fetch(*a, **k):
            calls[0] += 1
            if calls[0] > 2:                                  # image + mask of chunk 1 succeed, chunk 2 breaks
                raise OSError("archive gone")
            return real_fetch(*a, **k)
        drive = SlowDrive()
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(W, "find", lambda s, prod, *a: images if prod == "image" else masks), \
                mock.patch("requests.Session", FakeSession), mock.patch.object(W, "retrieve_ccds", fetch):
            with self.assertRaisesRegex(OSError, "archive gone"):
                W.run(plan, ["fX"], drive, None, work=d, min_free_gb=0, whole_sep=None)
        raw = "_manifests/planet_x2/fields/fX/raw"
        self.assertIn(f"{raw}/s2015_1/_done.json", drive.files)          # finished despite the later failure
        self.assertIn(f"{raw}/s2015_1/S1.tar.json", drive.files)
        self.assertNotIn(f"{raw}/s2015_2/_done.json", drive.files)

    def test_a_ccd_whose_mask_fails_is_dropped_with_its_image(self):
        key = "c4d_150101_010101"
        ccds = [("S1", 0.0, 0.0), ("S2", 0.1, 0.0), ("S3", 0.2, 0.0)]
        img, dqm = exposure(ccds, checksum=True), corrupt(exposure(ccds, checksum=True), "S2")
        for data in (img, dqm):
            FakeSession.blobs[hashlib.md5(data).hexdigest()] = data
        images = [dict(archive_filename=f"/x/{key}_ooi_VR_v1.fits.fz", md5sum=hashlib.md5(img).hexdigest())]
        masks = [dict(archive_filename=f"/x/{key}_ood_VR_v1.fits.fz", md5sum=hashlib.md5(dqm).hexdigest())]
        plan = dict(fields=[dict(name="fX", ra=200.0, dec=-10.0, keep_deg=1.28,
                                 chunks=[dict(folder="s2015_1", keys=[key], est_gb=0.001)])])
        drive = FakeDrive()
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(W, "find", lambda s, prod, *a: images if prod == "image" else masks), \
                mock.patch("requests.Session", FakeSession):
            W.run(plan, ["fX"], drive, None, work=d, min_free_gb=0)
        raw = "planet_x2/fields/fX/raw/s2015_1"
        self.assertEqual(sorted(k for k in drive.files if k.endswith(".tar")), [f"{raw}/S1.tar", f"{raw}/S3.tar"])
        done = json.loads(drive.files[f"_manifests/{raw}/_done.json"])
        self.assertEqual((done["exposures"], done["damaged"], done["no_ccd_in_field"]), ([key], [], []))
        self.assertEqual(done["checksum_drops"], {key: {"dqm": dict(md5=None, dropped=["S2"], bad=["S2"])}})

    def test_repair_plan_numbers_new_folders_after_the_plan(self):
        plan = dict(fields=[dict(name="fX", ra=1.0, dec=2.0, keep_deg=1.28, chunks=[
            dict(folder="s2014_1", keys=["a", "b", "c", "d"], est_gb=4.0),
            dict(folder="s2014_2", keys=["e"], est_gb=1.0),
            dict(folder="s2015_1", keys=["f", "g"], est_gb=2.0),
            dict(folder="s2016_1", keys=["h"], est_gb=1.0)])])
        raw = "_manifests/planet_x2/fields/fX/raw"
        drive = FakeDrive()

        def done(folder, damaged, **extra):
            drive.files[f"{raw}/{folder}/_done.json"] = json.dumps(dict(damaged=damaged, **extra)).encode()
        done("s2014_1", ["d"], unreachable=["b"])                              # unreachable ones are redone too
        done("s2014_2", [])
        done("s2015_1", ["g"])
        self.assertEqual(W.repair_plan(plan, ["fX"], drive)["fields"], [])          # s2016_1 is not done yet
        done("s2016_1", [])
        got = W.repair_plan(plan, ["fX"], drive)["fields"][0]["chunks"]
        self.assertEqual([(c["folder"], c["keys"], c["repairs"], c["est_gb"]) for c in got],
                         [("s2014_3", ["b", "d"], "s2014_1", 2.0), ("s2015_2", ["g"], "s2015_1", 1.0)])
        done("s2014_3", [], repairs="s2014_1")
        self.assertEqual([c["folder"] for c in W.repair_plan(plan, ["fX"], drive)["fields"][0]["chunks"]],
                         ["s2015_2"])
        self.assertEqual(W.repair_plan(plan, ["fY"], drive)["fields"], [])

    def test_mounted_drive_waits_for_google(self):
        with tempfile.TemporaryDirectory() as m:
            src = Path(m) / "a.tar"
            src.write_bytes(b"x" * 1000)
            drive = W.MountedDrive(m, wait_s=0)
            attrs = {"user.drive.id": b"local-12", "user.drive.md5": b""}
            with mock.patch("os.getxattr", lambda f, a: attrs[a], create=True):
                self.assertEqual(drive.upload(src, "b/a.tar")["md5Checksum"], "")             # still uploading
                attrs.update({"user.drive.id": b"1abc", "user.drive.md5": hashlib.md5(b"x" * 1000).hexdigest().encode()})
                self.assertEqual(drive.upload(src, "b/a.tar")["md5Checksum"], hashlib.md5(b"x" * 1000).hexdigest())

    def test_unreachable_file_is_skipped_and_listed(self):
        keys = ["c4d_150101_010101", "c4d_150102_010101"]
        images, masks = [], []
        for k in keys:
            for kind, rows in (("ooi", images), ("ood", masks)):
                data = exposure([("S1", 0.0, 0.0)], checksum=True)
                md5 = hashlib.md5(data).hexdigest() if k == keys[0] else "f" * 32      # the second never arrives
                FakeSession.blobs[md5] = data if k == keys[0] else None
                rows.append(dict(archive_filename=f"/x/{k}_{kind}_VR_v1.fits.fz", md5sum=md5))

        class Flaky(FakeSession):
            def get(self, url, stream, timeout):
                if "f" * 32 in url:
                    raise ConnectionError("archive did not answer")
                return super().get(url, stream, timeout)
        plan = dict(fields=[dict(name="fX", ra=200.0, dec=-10.0, keep_deg=1.28,
                                 chunks=[dict(folder="s2015_1", keys=keys, est_gb=0.001)])])
        drive = FakeDrive()
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(W, "find", lambda s, prod, *a: images if prod == "image" else masks), \
                mock.patch("requests.Session", Flaky), mock.patch.object(W.time, "sleep", lambda s: None):
            W.run(plan, ["fX"], drive, None, work=d, min_free_gb=0)
        done = json.loads(drive.files["_manifests/planet_x2/fields/fX/raw/s2015_1/_done.json"])
        self.assertEqual((done["exposures"], done["unreachable"], done["damaged"]), (keys[:1], keys[1:], []))
        self.assertEqual(done["retries"], 6)                       # every try of the header service for the missing file

    def check_drive(self, files, keys):
        tars = sorted(k for k in files if k.endswith(".tar"))
        want = ["planet_x2/fields/fX/raw/s2015_1/S1.tar", "planet_x2/fields/fX/raw/s2015_2/S1.tar"]
        self.assertEqual(tars, want[:len(tars)])
        self.assertEqual(len(tars), 1 + (len(keys) > 2))
        for t in tars:
            man = json.loads(files[f"_manifests/{t}.json"])
            data = files[t]
            self.assertTrue(CF.accept(t, man, (len(data), hashlib.md5(data).hexdigest())))
            with tarfile.open(fileobj=io.BytesIO(data)) as tar:
                self.assertEqual(sorted(tar.getnames()), sorted(man["files"]))
        done = json.loads(files["_manifests/planet_x2/fields/fX/raw/s2015_1/_done.json"])
        self.assertEqual(done["exposures"], keys[:2])
        self.assertEqual(len(json.loads(files[f"_manifests/{tars[0]}.json"])["files"]), 2 * len(keys[:2]))  # img + dqm


class RunWholeFiles(unittest.TestCase):
    """The same run with whole files streamed and MD5-checked (per_ccd=False)."""
    per_ccd = False
    test_run_stores_bundles_manifests_and_resumes = Run.test_run_stores_bundles_manifests_and_resumes
    check_drive = Run.check_drive


class Plan(unittest.TestCase):
    def test_overlap(self):
        self.assertAlmostEqual(float(CF.overlap([0.0], 1.0, 2.0)[0]), 1.0)
        self.assertAlmostEqual(float(CF.overlap([3.1], 1.0, 2.0)[0]), 0.0)
        rng = np.random.default_rng(1)
        p = rng.uniform(-1, 1, (400_000, 2))
        p = p[(p ** 2).sum(1) < 1] + [1.5, 0]                         # points of a unit disc 1.5 from the origin
        self.assertAlmostEqual(float(CF.overlap([1.5], 1.0, 1.2)[0]), float(((p ** 2).sum(1) < 1.44).mean()), places=2)

    def test_chunks_keep_order_and_limit(self):
        self.assertEqual(CF.chunk_items("abcde", [5, 5, 12, 1, 1], 10), [["a", "b"], ["c"], ["d", "e"]])

    def test_seasons_starting_in_one_year_get_distinct_folders(self):
        chunks = [dict(folder=f) for f in ("s2025", "s2025", "s2024", "s2025", "s2019V")]  # May (2 chunks), ..., Dec 2025
        self.assertEqual([c["folder"] for c in CF.number_chunks(chunks)],
                         ["s2025_1", "s2025_2", "s2024_1", "s2025_3", "s2019V_1"])
        old = [dict(folder=f) for f in ("s2025_1", "s2025_2", "s2025_1")]                 # a plan made before the fix
        self.assertEqual([c["folder"] for c in CF.number_chunks(old)], ["s2025_1", "s2025_2", "s2025_3"])

    def test_worker_refuses_repeated_folders(self):
        plan = dict(fields=[dict(name="fX", chunks=[dict(folder="s2025_1"), dict(folder="s2025_1")])])
        with self.assertRaisesRegex(ValueError, "repeat"):
            list(W.chunks(plan, ["fX"]))

    def test_notebook_holds_sources_and_plan(self):
        plan = dict(made="now", fields=[dict(name="f217-01", rank=2, ra=213.8, dec=-15.0, keep_deg=1.28, est_gb=1.0,
                                             chunks=[dict(folder="s2015_1", keys=["c4d_150101_010101"], nights=1, est_gb=1.0)])])
        nb = CF.notebook(plan)
        text = ["".join(c["source"]) for c in nb["cells"]]
        for p in CF.NOTEBOOK_SOURCES:
            self.assertIn(f"%%writefile /content/tno_fetch/{p.name}\n" + p.read_text(), text)
        packed = next(t for t in text if "PLAN = " in t).split('b64decode("')[1].split('"')[0]
        self.assertEqual(json.loads(gzip.decompress(base64.b64decode(packed))), plan)
        self.assertIn('FIELDS = "f217-01"', text[1])
        self.assertIn("DRY_RUN = True", text[1])
        compile("\n".join(t for t in text[5:] if not t.startswith("%")), "nb", "exec")


class KeptBytes(unittest.TestCase):
    def test_skips_files_renamed_while_counting(self):
        import tempfile
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/"a.fits").write_bytes(b"x"*10)
            (Path(d)/"b.fits.part").write_bytes(b"y"*5)
            real = Path.stat
            def stat(self, *a, **k):
                if self.name.endswith(".part"):
                    raise FileNotFoundError(self)
                return real(self, *a, **k)
            with mock.patch.object(Path, "stat", stat):
                self.assertEqual(W.kept_bytes(d), 10)


if __name__ == "__main__":
    unittest.main()
