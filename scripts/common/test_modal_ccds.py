"""The Modal CCD route writes the same bytes as fits_stream on this Mac, and checks what it moves."""
import hashlib
import io
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fits_stream  # noqa: E402
import modal_ccds as mc  # noqa: E402


NS = vars(fits_stream)


def mef(names, checksum=False):
    hdus = [fits.PrimaryHDU(header=fits.Header([("OBSID", "test")]))]
    rng = np.random.default_rng(1)
    for n in names:
        hdus.append(fits.CompImageHDU(rng.normal(size=(40, 30)).astype(np.float32), name=n))
    buf = io.BytesIO()
    fits.HDUList(hdus).writeto(buf, checksum=checksum)
    return buf.getvalue()


def stored(reply, name):
    """What the direct route's ?hdus= branch (Field.retrieve) writes for one CCD: primary + that extension."""
    with fits.open(io.BytesIO(reply), disable_image_compression=True) as h:
        primary = reply[:h.fileinfo(1)["hdrLoc"]]
        i = next(k for k in range(1, len(h)) if h[k].name == name)
        info = h.fileinfo(i)
        return primary + reply[info["hdrLoc"]:info["datLoc"] + info["datSpan"]]


def chunks(data, size=1000):
    for i in range(0, len(data), size):
        yield data[i:i + size]


class TestModalCcds(unittest.TestCase):
    def test_same_bytes_as_mac_route(self):
        data = mef(["N1", "N2", "S1", "S5"])
        md5 = hashlib.md5(data).hexdigest()
        want = [[2, "N2"], [4, "S5"]]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "mac").mkdir()
            fits_stream.extract_stream(chunks(data), want, lambda e: d / "mac" / f"c4d_150101_000000_{e}_img.fits",
                                       expected_md5=md5, verify_full=True)
            job = ["c4d_150101_000000", "img", md5, len(data), want]
            bundle, index, got = mc.cut(job, chunks(data), NS, d / "worker")
            self.assertEqual(got, len(data))
            self.assertEqual([i[0] for i in index], ["c4d_150101_000000_N2_img.fits", "c4d_150101_000000_S5_img.fits"])
            (d / "raw").mkdir()
            n = mc.unpack(bundle, index, d / "raw")
            self.assertEqual(n, sum(i[2] for i in index))
            for name in ("c4d_150101_000000_N2_img.fits", "c4d_150101_000000_S5_img.fits"):
                self.assertEqual((d / "raw" / name).read_bytes(), (d / "mac" / name).read_bytes())
                with fits.open(d / "raw" / name) as h:
                    self.assertEqual(h[1].name, name.split("_")[3])

    def test_bad_archive_md5_writes_nothing(self):
        data = mef(["N1", "N2"])
        with tempfile.TemporaryDirectory() as d:
            job = ["c4d_150101_000000", "img", "0" * 32, len(data), [[1, "N1"]]]
            with self.assertRaisesRegex(ValueError, "MD5 mismatch"):
                mc.cut(job, chunks(data), NS, Path(d))
            self.assertEqual(list(Path(d).glob("*.fits")), [])

    def test_hdus_reply_same_bytes_as_direct_route(self):
        reply = mef(["N2", "S5"], checksum=True)  # what ?hdus=2,4 sends
        job = ["c4d_150101_000000", "dqm", "a" * 32, None, [[2, "N2"], [4, "S5"]]]
        self.assertEqual(mc.mode_of(job), "hdus")  # size unknown: per CCD
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            bundle, index, got = mc.cut_hdus(job, chunks(reply, 997), NS, d / "w")
            self.assertEqual(got, len(reply))
            (d / "raw").mkdir()
            mc.unpack(bundle, index, d / "raw")
            for name in ("N2", "S5"):
                self.assertEqual((d / "raw" / f"c4d_150101_000000_{name}_dqm.fits").read_bytes(), stored(reply, name))

    def test_hdus_reply_checked_per_ccd(self):
        reply = bytearray(mef(["N2", "S5"], checksum=True))
        with fits.open(io.BytesIO(bytes(reply)), disable_image_compression=True) as h:
            at = h.fileinfo(2)["datLoc"] + 10
            self.assertEqual(mc.word_sum(bytes(reply[h.fileinfo(2)["datLoc"]:h.fileinfo(2)["datLoc"] + h.fileinfo(2)["datSpan"]])),
                             int(h[2].header["DATASUM"]))
        reply[at] ^= 0xFF
        job = ["c4d_150101_000000", "img", "a" * 32, None, [[2, "N2"], [4, "S5"]]]
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "DATASUM mismatch"):
                mc.cut_hdus(job, chunks(bytes(reply)), NS, Path(d))
            with self.assertRaisesRegex(ValueError, "unexpected CCD"):
                mc.cut_hdus(["c4d_150101_000000", "img", "a" * 32, None, [[2, "N2"], [3, "N3"]]], chunks(mef(["N2", "S5"], True)), NS, Path(d))
            with self.assertRaisesRegex(ValueError, "truncated"):
                mc.cut_hdus(job, chunks(mef(["N2", "S5"], True)[:-3000]), NS, Path(d))
            no_sum = mef(["N2", "S5"])
            with self.assertRaisesRegex(ValueError, "DATASUM"):
                mc.cut_hdus(job, chunks(no_sum), NS, Path(d))

    def test_modes_and_workers(self):
        few = ["c4d_150101_000000", "img", "a" * 32, 1, [[i, f"N{i}"] for i in range(1, 21)]]
        many = ["c4d_150101_000001", "img", "a" * 32, 1, [[i, f"N{i}"] for i in range(1, 22)]]
        few[3] = many[3] = 318_000_000
        mask = ["c4d_150101_000002", "dqm", "a" * 32, 7_000_000, [[1, "N1"]]]
        self.assertEqual((mc.mode_of(few), mc.mode_of(many), mc.mode_of(mask)), ("hdus", "whole", "whole"))
        self.assertEqual(mc.workers_for([many] * 50 + [mask] * 50), 1)
        self.assertEqual(mc.workers_for([few] * 12), 1)
        self.assertEqual(mc.workers_for([few] * 13), 2)
        self.assertEqual(mc.workers_for([few] * 500), 4)
        self.assertEqual([j[0][-1] for j in mc.order([mask, many, few])], ["0", "1", "2"])

    def test_drain_takes_until_empty(self):
        import threading
        left, seen, lock = list(range(30)), [], threading.Lock()

        def take():
            with lock:
                return left.pop() if left else None

        def work(j):
            with lock:
                seen.append(j)
        mc.drain(take, work, streams=8)
        self.assertEqual(sorted(seen), list(range(30)))

    def test_unpack_rejects_damaged_bundle(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "b").write_bytes(b"abcdef")
            with self.assertRaisesRegex(ValueError, "verification failed"):
                mc.unpack(d / "b", [["c4d_150101_000000_N1_img.fits", 0, 6, "0" * 32]], d)
            self.assertFalse((d / "c4d_150101_000000_N1_img.fits").exists())

    def test_retry_rules(self):
        calls = []

        def flaky(job):
            calls.append(1)
            raise ValueError("MD5 mismatch: expected a, got b")
        with self.assertRaisesRegex(ValueError, "MD5"):
            mc.retrying(flaky, wait_s=0)(["c4d_150101_000000", "img"])
        self.assertEqual(len(calls), 2)  # a second mismatch means the archive copy is damaged
        calls.clear()

        def network(job):
            calls.append(1)
            if len(calls) < 3:
                raise ConnectionResetError("cut")
            return "ok"
        self.assertEqual(mc.retrying(network, wait_s=0)(["c4d_150101_000000", "img"]), "ok")

    def test_retries_share_the_whole_file_budget(self):
        download = mock.Mock(side_effect=[ConnectionResetError(), "ok", ConnectionResetError(), "unexpected"])
        call = mc.retrying(download, wait_s=0, retry_bytes=150)
        self.assertEqual(call(["c4d_150101_000000", "img", "a"*32, 100]), "ok")
        with self.assertRaisesRegex(RuntimeError, "budget exhausted"):
            call(["c4d_150101_000001", "img", "b"*32, 100])
        self.assertEqual(download.call_count, 3)

    def test_headers_use_the_same_bundle_transport(self):
        job = ["c4d_150101_000000", "hdr", "a"*32, None, []]
        self.assertEqual(mc.mode_of(mc.validate([job])[0]), "header")
        with self.assertRaises(ValueError):
            mc.validate([[*job[:4], [[1, "N1"]]]])
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            data = b'[{"EXPNUM":123},{"EXTNAME":"N1"}]'
            bundle, index, size = mc.header_bundle(job, io.BytesIO(data), folder / "worker")
            self.assertEqual(mc.unpack(bundle, index, folder), size)
            self.assertEqual((folder / "c4d_150101_000000_hdr.json").read_bytes(), data)
            with self.assertRaises(ValueError):
                mc.header_bundle(job, io.BytesIO(b"[]"), folder / "worker")

    def test_validate(self):
        good = [["c4d_150101_000000", "img", "a" * 32, 10, [[1, "N1"]]]]
        self.assertEqual(mc.validate(good), good)
        for bad in (["../x", "img", "a" * 32, 10, [[1, "N1"]]], ["c4d_150101_000000", "img", "a" * 32, 10, [[1, "../N1"]]],
                    ["c4d_150101_000000", "raw", "a" * 32, 10, [[1, "N1"]]]):
            with self.assertRaises(ValueError):
                mc.validate([bad])
        with self.assertRaises(ValueError):
            mc.validate(good + good)

    def test_jobs_only_for_missing(self):
        import cross_archive as ca
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "c4d_150101_000000_N1_img.fits").write_bytes(b"x")
            plan = [["c4d_150101_000000", dict(md5sum="a" * 32, filesize=10), dict(md5sum="b" * 32, filesize=5), [[1, "N1"], [2, "N2"]]]]
            self.assertEqual(ca.modal_jobs(plan, d), [["c4d_150101_000000", "img", "a" * 32, 10, [[2, "N2"]]],
                                                      ["c4d_150101_000000", "dqm", "b" * 32, 5, [[1, "N1"], [2, "N2"]]]])


class TestArchiveRouting(unittest.TestCase):
    def setUp(self):
        import cross_archive as ca
        self.ca = ca
        self.plan = [["c4d_150101_000000", {"md5sum": "a"*32}, {"md5sum": "b"*32}, [[1, "S1"]]]]
        self.raw = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(ca, "RAW", self.raw))
        self.direct = self.enterContext(mock.patch.object(ca, "_fetch_direct"))
        self.worker = self.enterContext(mock.patch.object(ca.subprocess, "run"))

    def test_scope_overrides_small_batch_and_skips_cached_files(self):
        import json
        key = self.plan[0][0]
        (self.raw / f"{key}_S1_img.fits").touch()

        def run(cmd, check):
            self.assertTrue(check)
            self.assertEqual(Path(cmd[-3]).name, "modal_ccds.py")
            self.assertEqual(json.loads(Path(cmd[-2]).read_text()), [[key, "dqm", "b"*32, None, [[1, "S1"]]]])
            (self.raw / f"{key}_S1_dqm.fits").write_bytes(b"mask")

        self.worker.side_effect = run
        done = mock.Mock()
        self.ca.fetch(self.plan, total_bytes=1_000_000_001, on_done=done)
        self.ca.fetch(self.plan, total_bytes=1_000_000_001)
        done.assert_called_once()
        self.worker.assert_called_once()
        self.direct.assert_not_called()

    def test_boundary_and_incomplete_worker(self):
        self.ca.fetch(self.plan, total_bytes=1_000_000_000)
        self.direct.assert_called_once()
        self.worker.assert_not_called()
        self.direct.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            self.ca.fetch(self.plan, total_bytes=1_000_000_001)
        self.direct.assert_not_called()

    def test_missing_file_sizes_and_worker_failure(self):
        plan = [[f"c4d_150101_{i:06}", *self.plan[0][1:]] for i in range(200)]
        self.worker.side_effect = OSError("worker unavailable")
        with self.assertRaisesRegex(OSError, "worker unavailable"):
            self.ca.fetch(plan)
        self.direct.assert_not_called()


if __name__ == "__main__":
    unittest.main()
