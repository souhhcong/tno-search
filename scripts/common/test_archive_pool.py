import concurrent.futures as cf
import hashlib
import http.server
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

import cross_archive as ca
import cross_plan as cp
import cross_season as cs
import field_search
import fits_stream as fs
import numpy as np
import requests
from archive_pool import ArchivePool, PinnedIPAdapter
from astropy.io import fits


class TestPinnedIPAdapter(unittest.TestCase):
    def test_loopback_host_header_and_keepalive(self):
        seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                seen.append((self.headers.get("Host"), self.client_address[1]))
                body = b"ok"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            session = requests.Session()
            session.trust_env = False
            adapter = PinnedIPAdapter(
                "astroarchive.noirlab.edu",
                "127.0.0.1",
                pool_connections=1,
                pool_maxsize=2,
                pool_block=True,
            )
            session.mount("http://", adapter)
            try:
                url = f"http://astroarchive.noirlab.edu:{port}/ping"
                r1 = session.get(url, timeout=5)
                r2 = session.get(url, timeout=5)
                self.assertEqual(r1.text, "ok")
                self.assertEqual(r2.text, "ok")
            except requests.exceptions.ConnectionError as ex:
                if "Operation not permitted" in str(ex):
                    self.skipTest("loopback connect blocked in sandbox")
                raise
            finally:
                session.close()
        finally:
            server.shutdown()
            server.server_close()

        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0][0], f"astroarchive.noirlab.edu:{port}")
        self.assertEqual(seen[1][0], f"astroarchive.noirlab.edu:{port}")
        # Keep-alive reuses the same client TCP port.
        self.assertEqual(seen[0][1], seen[1][1])

    def test_https_sni_and_proxy_bypass(self):
        adapter = PinnedIPAdapter("astroarchive.noirlab.edu", "198.51.100.10")
        req = requests.Request(
            "GET", "https://astroarchive.noirlab.edu/api/retrieve/abc/"
        ).prepare()
        adapter.add_headers(req)
        self.assertEqual(req.headers["Host"], "astroarchive.noirlab.edu")

        captured = {}

        def fake_conn(**kwargs):
            captured.update(kwargs)
            return object()

        with patch.object(adapter.poolmanager, "connection_from_host", side_effect=fake_conn):
            adapter.get_connection_with_tls_context(req, verify=True)

        self.assertEqual(captured["host"], "198.51.100.10")
        self.assertEqual(captured["pool_kwargs"]["assert_hostname"], "astroarchive.noirlab.edu")
        self.assertEqual(captured["pool_kwargs"]["server_hostname"], "astroarchive.noirlab.edu")

        # When a proxy is configured, pinning is bypassed and super() handles it.
        with patch.object(
            requests.adapters.HTTPAdapter,
            "get_connection_with_tls_context",
            return_value="proxied",
        ) as sup:
            out = adapter.get_connection_with_tls_context(
                req, verify=True, proxies={"https": "http://127.0.0.1:8080"}
            )
        self.assertEqual(out, "proxied")
        sup.assert_called_once()


class TestArchivePool(unittest.TestCase):
    def test_per_host_cap_and_distribution(self):
        ips = ["10.0.0.1", "10.0.0.2", "10.0.0.3"]
        per_host = 3
        active = {ip: 0 for ip in ips}
        peak = {ip: 0 for ip in ips}
        counts = {ip: 0 for ip in ips}
        lock = threading.Lock()

        with ArchivePool(ips=ips, per_host=per_host) as pool:
            self.assertEqual(pool.capacity, 9)

            def work(_):
                ip, _ = pool.acquire()
                try:
                    with lock:
                        active[ip] += 1
                        counts[ip] += 1
                        peak[ip] = max(peak[ip], active[ip])
                    time.sleep(0.02)
                finally:
                    with lock:
                        active[ip] -= 1
                    pool.release(ip, ok=True)

            with cf.ThreadPoolExecutor(12) as ex:
                list(ex.map(work, range(36)))

        for ip in ips:
            self.assertLessEqual(peak[ip], per_host)
            self.assertGreater(counts[ip], 0)

    def test_failover_rotation_and_limit_decrement(self):
        ips = ["10.0.0.1", "10.0.0.2", "10.0.0.3"]
        with ArchivePool(ips=ips, per_host=4, cooldown=0.05) as pool:
            ip1, _ = pool.acquire()
            pool.release(ip1, ok=False, throttled=True)
            self.assertEqual(pool._limit[ip1], 3)
            # Next acquire avoiding ip1 must pick a different IP.
            ip2, _ = pool.acquire(avoid={ip1})
            self.assertNotEqual(ip2, ip1)
            pool.release(ip2, ok=True)

    def test_single_ip_caps_capacity(self):
        with ArchivePool(ips=["10.0.0.1"], per_host=7) as pool:
            self.assertEqual(pool.capacity, 7)


class TestBuildJobs(unittest.TestCase):
    def _plan(self, n_exps, n_ccds):
        want = [[i, f"N{i}"] for i in range(1, n_ccds + 1)]
        return [
            [f"exp_{k:02d}", {"md5sum": f"im{k}"}, {"md5sum": f"dq{k}"}, want]
            for k in range(n_exps)
        ]

    def test_no_unnecessary_chunk_splitting_and_lpt_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            # 25 exposures x 5 CCDs with 21 workers -> 1 img request per exposure (no CHUNK=3 split)
            jobs = ca.build_jobs(self._plan(25, 5), raw, chunk=16, workers=21)
            img_jobs = [j for j in jobs if j[1] == "img"]
            dqm_jobs = [j for j in jobs if j[1] == "dqm"]
            self.assertEqual(len(img_jobs), 25)
            self.assertEqual(len(dqm_jobs), 25)
            self.assertTrue(all(len(j[3]) == 5 for j in img_jobs))
            # All img jobs precede dqm jobs (LPT).
            self.assertTrue(all(j[1] == "img" for j in jobs[:25]))
            self.assertTrue(all(j[1] == "dqm" for j in jobs[25:]))

            # 25 exposures x 14 CCDs -> still 1 img request per exposure with chunk=16
            jobs14 = ca.build_jobs(self._plan(25, 14), raw, chunk=16, workers=21)
            img14 = [j for j in jobs14 if j[1] == "img"]
            self.assertEqual(len(img14), 25)
            self.assertTrue(all(len(j[3]) == 14 for j in img14))

    def test_adaptive_split_when_few_exposures(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            # 2 exposures x 12 high-HDU CCDs (not streamable: 51 / 12 > 2.5) with 6 workers
            # -> splits to 4 CCDs per request (never < 4)
            plan = [
                [
                    f"exp_{k:02d}",
                    {"md5sum": f"img{k}"},
                    {"md5sum": f"dqm{k}"},
                    [[40 + i, f"S{i}"] for i in range(12)],
                ]
                for k in range(2)
            ]
            jobs = ca.build_jobs(plan, raw, chunk=16, workers=6)
            img_jobs = [j for j in jobs if j[1] == "img"]
            self.assertEqual(len(img_jobs), 6)
            self.assertTrue(all(len(j[3]) == 4 for j in img_jobs))

    def test_build_jobs_does_not_split_streamable_exposure(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            # 26 CCDs up to HDU 60 -> 60 <= 26 * 2.5 -> streamable as 1 whole-file job
            plan = [
                [
                    "exp_00",
                    {"md5sum": "img0"},
                    {"md5sum": "dqm0"},
                    [[35 + i, f"S{i}"] for i in range(26)],
                ]
            ]
            jobs = ca.build_jobs(plan, raw, chunk=16, workers=24)
            img_jobs = [j for j in jobs if j[1] == "img"]
            self.assertEqual(len(img_jobs), 1)
            self.assertEqual(len(img_jobs[0][3]), 26)

    def test_priority_and_cached_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            plan = self._plan(3, 3)
            # Mark exp_00 N1 img as already cached.
            (raw / "exp_00_N1_img.fits").write_bytes(b"cached")
            priority = {"exp_02_N1_img.fits", "exp_02_N1_dqm.fits"}
            jobs = ca.build_jobs(plan, raw, chunk=16, workers=2, priority=priority)
            # Priority exposure img comes first, then priority dqm, then remaining img, then dqm.
            self.assertEqual(jobs[0][0], "exp_02")
            self.assertEqual(jobs[0][1], "img")
            self.assertEqual(jobs[1][0], "exp_02")
            self.assertEqual(jobs[1][1], "dqm")
            # exp_00 img should only have 2 CCDs (N2, N3).
            exp0_img = next(j for j in jobs if j[0] == "exp_00" and j[1] == "img")
            self.assertEqual([w[1] for w in exp0_img[3]], ["N2", "N3"])


class TestFixedTrackReserveAndTwoPhase(unittest.TestCase):
    def test_schedule_fixed_track_and_write_false(self):
        # Verify hold=True with trajectories uses radius=38 (no 50"/yr cone) and write=False writes nothing.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            # Minimal header with 2 CCDs: one at the fixed track, one 100" away (inside 138" cone, outside 38").
            hdr = [
                {},
                {
                    "EXTNAME": "N1",
                    "NAXIS1": 100,
                    "NAXIS2": 100,
                    "CRVAL1": 8.0,
                    "CRVAL2": -43.0,
                    "CRPIX1": 50.0,
                    "CRPIX2": 50.0,
                    "CD1_1": -0.263 / 3600,
                    "CD1_2": 0.0,
                    "CD2_1": 0.0,
                    "CD2_2": 0.263 / 3600,
                },
                {
                    "EXTNAME": "N2",
                    "NAXIS1": 100,
                    "NAXIS2": 100,
                    "CRVAL1": 8.0,
                    "CRVAL2": -43.0 + 100.0 / 3600,
                    "CRPIX1": 50.0,
                    "CRPIX2": 50.0,
                    "CD1_1": -0.263 / 3600,
                    "CD1_2": 0.0,
                    "CD2_1": 0.0,
                    "CD2_2": 0.263 / 3600,
                },
            ]
            (raw / "exp1_hdr.json").write_text(json.dumps(hdr))
            rows = [["exp1", {"mjd_obs": 57702.0 + 730.5}, {}, []]]
            job = dict(
                name="t0_0",
                ref=57702.0,
                point=[8.0, -43.0],
                q=[0.0, 0.0, 0.0, 0.0, 1.0 / 1000.0],
                tier=0,
            )
            with patch.object(cp, "ROOT", root), patch.object(cp, "RAW", raw):
                cone = cp.schedule([job], rows, hold=True, trajectories=None, write=False)
                fixed = cp.schedule(
                    [job], rows, hold=True, trajectories={"t0_0": job["q"]}, write=False
                )
            self.assertFalse((root / "reserve.json").exists())
            cone_ccds = {w[1] for w in cone[0][3]}
            fixed_ccds = {w[1] for w in fixed[0][3]}
            self.assertIn("N1", fixed_ccds)
            self.assertNotIn("N2", fixed_ccds)
            self.assertIn("N2", cone_ccds)

    def test_cross_season_two_phase_and_linked_reserve(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "inventory.json").write_text("[]")
            job = dict(
                name="t0_0",
                point=[8.0, -43.0],
                ref=57702.0,
                times=[57700.0, 57704.0],
                q=[0.0, 0.0, 0.0, 0.0, 0.001],
                rank=0.9,
                score=None,
                tier=0,
                aliases=[],
            )
            (root / "queue.json").write_text(json.dumps([job]))
            (root / "adjacent.json").write_text("[]")
            order = []

            def fake_eval(j, stage, adj=None):
                order.append(stage)
                return dict(
                    nights=8,
                    score=3.0,
                    drop=2.0,
                    eligible=True,
                    accepted=False,
                    positive={"score": 3.0},
                    negative={"score": 3.0},
                    baseline={"score": 1.0},
                    q=j["q"],
                    nightly={},
                )

            with (
                patch.object(cs, "ROOT", root),
                patch.object(cs, "queue", return_value=[job]),
                patch.object(cs, "evaluate", side_effect=fake_eval),
                patch.object(cs, "prepare") as prep,
                patch.object(sys, "argv", ["cross_season.py", "--linked-reserve"]),
            ):
                cs.main()

            self.assertEqual(order, ["adjacent"])
            prep.assert_not_called()

    def test_cross_season_default_reserve_uses_original_area(self):
        for flag, expect_trajs in [(False, False), (True, True)]:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "inventory.json").write_text("[]")
                job = dict(
                    name="t0_0",
                    point=[8.0, -43.0],
                    ref=57702.0,
                    times=[57700.0, 57704.0],
                    q=[0.0, 0.0, 0.0, 0.0, 0.001],
                    rank=0.9,
                    score=None,
                    tier=0,
                    aliases=[],
                )
                (root / "queue.json").write_text(json.dumps([job]))
                (root / "adjacent.json").write_text("[]")
                seen_calls = []

                def fake_prepare(hold, trajectories=None, write=True, names=None):
                    seen_calls.append((hold, trajectories, write, names))
                    return []

                def fake_eval(j, stage, adj=None):
                    return dict(
                        nights=8,
                        score=3.0,
                        drop=2.0,
                        eligible=True,
                        accepted=False,
                        positive={"score": 3.0},
                        negative={"score": 3.0},
                        baseline={"score": 1.0},
                        q=j["q"],
                        nightly={},
                    )

                argv = ["cross_season.py"] + (["--narrow-reserve"] if flag else [])
                with (
                    patch.object(cs, "ROOT", root),
                    patch.object(cs, "queue", return_value=[job]),
                    patch.object(cs, "evaluate", side_effect=fake_eval),
                    patch.object(cs, "prepare", side_effect=fake_prepare),
                    patch.object(sys, "argv", argv),
                ):
                    cs.main()

                self.assertEqual(len(seen_calls), 1)
                hold, trajs, _, names = seen_calls[0]
                self.assertTrue(hold)
                self.assertIsNone(names)
                if expect_trajs:
                    self.assertIsNotNone(trajs)
                    self.assertIn("t0_0", trajs)
                else:
                    self.assertIsNone(trajs)


class TestFitsStreamAndHedging(unittest.TestCase):
    def _make_mef(self):
        # Build a valid multi-extension FITS byte stream: Primary + 5 extensions
        # with PCOUNT>0 and a COMMENT card containing "END     " mid-card.
        def pad_hdr(cards):
            raw = b"".join(c.ljust(80).encode("ascii") for c in cards + ["END"])
            rem = len(raw) % 2880
            return raw + (b" " * (2880 - rem) if rem else b"")

        primary = pad_hdr(
            [
                "SIMPLE  =                    T",
                "BITPIX  =                    8",
                "NAXIS   =                    0",
                "EXTEND  =                    T",
                "COMMENT   This card mentions END     mid-card and must not end header",
            ]
        )
        parts = [primary]
        exts = {}
        for idx in range(1, 6):
            name = f"N{idx}"
            pcount = 100 * idx
            hdr = pad_hdr(
                [
                    "XTENSION= 'BINTABLE'",
                    "BITPIX  =                    8",
                    "NAXIS   =                    2",
                    "NAXIS1  =                    8",
                    "NAXIS2  =                   10",
                    f"PCOUNT  =                 {pcount}",
                    "GCOUNT  =                    1",
                    "TFIELDS =                    1",
                    "TFORM1  = '1QB     '",
                    f"EXTNAME = '{name}   '",
                ]
            )
            raw_len = 8 * 10 + pcount
            pad_len = ((raw_len + 2879) // 2880) * 2880
            data = bytes([idx]) * raw_len + b"\x00" * (pad_len - raw_len)
            exts[idx] = (name, hdr + data)
            parts.append(hdr + data)
        return primary, exts, b"".join(parts)

    def test_extract_stream_early_stop_and_exact_bytes(self):
        primary, exts, mef = self._make_mef()
        # Deliver in 1024-byte chunks and track how many bytes are consumed.
        chunks = [mef[i : i + 1024] for i in range(0, len(mef), 1024)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            want = [(2, "N2"), (4, "N4")]
            read_bytes = fs.extract_stream(
                iter(chunks), want, lambda ext: root / f"test_{ext}.fits"
            )
            # HDU 5 was never read because we stopped right after HDU 4.
            self.assertLess(read_bytes, len(mef))
            for idx, name in want:
                out = root / f"test_{name}.fits"
                self.assertEqual(out.read_bytes(), primary + exts[idx][1])
                with fits.open(out, disable_image_compression=True) as hdus:
                    self.assertEqual(hdus[1].name, name)

            # Mismatched EXTNAME raises ValueError.
            with self.assertRaises(ValueError):
                fs.extract_stream(
                    iter(chunks), [(2, "WRONG")], lambda ext: root / f"bad_{ext}.fits"
                )

    def test_should_stream_thresholds(self):
        self.assertTrue(fs.should_stream("img", [(1, "N1"), (2, "N2"), (3, "N3")], max_extra=2))
        self.assertTrue(fs.should_stream("img", [(2, "N2"), (3, "N3"), (5, "N5")], max_extra=2))
        self.assertFalse(fs.should_stream("img", [(8, "N8"), (9, "N9"), (14, "N14")], max_extra=2))
        self.assertFalse(fs.should_stream("img", [(20, "S1"), (30, "S2"), (40, "S3"), (50, "S4")]))
        # Many CCDs at <= 2.5x ratio stream whole-file
        self.assertTrue(fs.should_stream("img", [(17 + i, f"S{i}") for i in range(12)]))
        self.assertTrue(fs.should_stream("img", [(37 + i, f"S{i}") for i in range(25)]))
        # Small dqm stays on ?hdus=, multi-CCD dqm streams whole-file
        self.assertFalse(fs.should_stream("dqm", [(1, "N1"), (2, "N2")], max_extra=2))
        self.assertTrue(fs.should_stream("dqm", [(i + 1, f"N{i+1}") for i in range(10)]))

    def test_extract_stream_full_md5_verification(self):
        primary, exts, mef = self._make_mef()
        good_md5 = hashlib.md5(mef).hexdigest()
        bad_md5 = "0" * 32
        want = [(2, "N2"), (4, "N4")]

        # Valid MD5 drains to EOF and commits exact HDU files.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chunks = [mef[i : i + 1024] for i in range(0, len(mef), 1024)]
            read_bytes = fs.extract_stream(
                iter(chunks),
                want,
                lambda ext: root / f"ok_{ext}.fits",
                expected_md5=good_md5,
                verify_full=True,
            )
            self.assertEqual(read_bytes, len(mef))
            for idx, name in want:
                self.assertEqual((root / f"ok_{name}.fits").read_bytes(), primary + exts[idx][1])
            self.assertEqual(list(root.glob("*.part")), [])

        # Mismatched MD5 raises ValueError and leaves zero output or .part files.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chunks = [mef[i : i + 1024] for i in range(0, len(mef), 1024)]
            with self.assertRaises(ValueError):
                fs.extract_stream(
                    iter(chunks),
                    want,
                    lambda ext: root / f"bad_{ext}.fits",
                    expected_md5=bad_md5,
                    verify_full=True,
                )
            self.assertEqual(list(root.iterdir()), [])

    def _retrieve(self, replies, **kwargs):
        """Run Field.retrieve against canned replies. Returns the URLs, saved files and log."""
        urls, log = [], []

        class Reply:
            headers, raw = {}, None

            def __init__(self, body):
                self.body = body

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def raise_for_status(self):
                pass

            def close(self):
                pass

            def iter_content(self, n):
                return (self.body[i : i + n] for i in range(0, len(self.body), n))

        def get(url, **_):
            urls.append(url)
            return Reply(replies[min(len(urls), len(replies)) - 1])

        with tempfile.TemporaryDirectory() as td:
            field = field_search.Field.__new__(field_search.Field)
            field.raw = Path(td)
            field.log = lambda **row: log.append(row)
            error = None
            with (
                patch.object(field_search.requests, "get", get),
                patch.object(field_search.time, "sleep", lambda _: None),
                patch.object(field_search, "RESERVE", 0),
            ):
                try:
                    field.retrieve("exp", "img", self.good_md5, [(1, "S29")], **kwargs)
                except Exception as ex:
                    error = ex
            return urls, sorted(p.name for p in Path(td).iterdir()), log, error

    def _file(self, fill):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "a.fits"
            data = np.full((64, 64), fill, dtype="i4")
            fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data, name="S29")]).writeto(path)
            return path.read_bytes()

    def test_checked_download_never_falls_back(self):
        good, wrong = self._file(1), self._file(2)
        self.good_md5 = hashlib.md5(good).hexdigest()
        checked = dict(force_stream=True, verify_md5=True)

        # Two bad copies stop the download and save nothing.
        urls, saved, log, error = self._retrieve([wrong], **checked)
        self.assertIsInstance(error, field_search.DamagedFile)
        self.assertEqual((len(urls), saved), (2, []))
        self.assertFalse([u for u in urls if "hdus" in u])
        self.assertEqual([r["stage"] for r in log], ["download_error"] * 2)

        # One bad copy is retried and the good one is kept.
        urls, saved, log, error = self._retrieve([wrong, good], **checked)
        self.assertIsNone(error)
        self.assertEqual((len(urls), saved), (2, ["exp_S29_img.fits"]))
        self.assertTrue(log[-1]["verified"])

        # Cut connections are retried as whole files, never as unchecked CCDs.
        urls, saved, log, error = self._retrieve([good[:4000]] * 3 + [good], **checked)
        self.assertIsNone(error)
        self.assertEqual((len(urls), saved), (4, ["exp_S29_img.fits"]))
        self.assertFalse([u for u in urls if "hdus" in u])

        # Requests that never asked for a checksum keep the old fallback.
        urls, saved, _, error = self._retrieve([good[:4000]] * 2 + [good], force_stream=True)
        self.assertIsNone(error)
        self.assertIn("hdus", urls[2])
        self.assertEqual(saved, ["exp_S29_img.fits"])

    def test_ewma_routing_and_limit_recovery(self):
        ips = ["10.0.0.1", "10.0.0.2"]
        with ArchivePool(ips=ips, per_host=4, cooldown=0.01) as pool:
            # Make ip2 much slower than ip1 via EWMA.
            ip, _ = pool.acquire()
            pool.release(ip, ok=True, elapsed=2.0)
            other = [x for x in ips if x != ip][0]
            pool._ewma[other] = 60.0
            picked, _ = pool.acquire()
            self.assertEqual(picked, ip)
            pool.release(picked, ok=True, elapsed=2.0)

            # Throttle ip1, then verify limit recovers after 6 clean successes.
            pool.release(ip, ok=False, throttled=True)
            self.assertEqual(pool._limit[ip], 3)
            for _ in range(6):
                pool.release(ip, ok=True, elapsed=2.0)
            self.assertEqual(pool._limit[ip], 4)

    def test_speculative_tail_hedging(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            plan = [["exp_01", {"md5sum": "m1"}, {"md5sum": "d1"}, [[1, "N1"]]]]
            calls = []
            done_count = []

            def fake_retrieve(self_field, key, kind, md5, want, pool=None, cancel=None, on_start=None, avoid_ips=None, **kw):
                ip, _ = pool.acquire(avoid=avoid_ips or ())
                try:
                    if on_start:
                        on_start(ip, True)
                    calls.append((kind, ip, bool(avoid_ips)))
                    if kind == "img" and not avoid_ips:
                        # Primary stalls until hedged copy cancels it.
                        cancel.wait(timeout=5.0)
                        return
                    (raw / f"{key}_N1_{kind}.fits").write_bytes(b"ok")
                finally:
                    pool.release(ip, ok=True, elapsed=0.05)

            with (
                patch.object(ca, "ROOT", root),
                patch.object(ca, "RAW", raw),
                patch.object(ca, "HEDGE_STREAM", 0.05),
                patch.object(ca, "HEDGE_HDUS", 0.05),
                patch.object(ca, "ArchivePool", lambda per_host=8: ArchivePool(ips=["10.0.0.1", "10.0.0.2"], per_host=per_host)),
                patch.object(ca.Field, "retrieve", fake_retrieve),
            ):
                ca.fetch(plan, on_done=lambda: done_count.append(1))

            # 2 logical jobs (img + dqm) -> on_done called exactly twice.
            self.assertEqual(len(done_count), 2)
            # img was hedged onto a different IP.
            img_calls = [c for c in calls if c[0] == "img"]
            self.assertEqual(len(img_calls), 2)
            self.assertNotEqual(img_calls[0][1], img_calls[1][1])

    def test_no_hedge_after_first_byte(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            plan = [["exp_01", {"md5sum": "m1"}, {"md5sum": "d1"}, [[1, "N1"]]]]
            calls = []

            def fake_retrieve(
                self_field, key, kind, md5, want, pool=None, cancel=None,
                on_start=None, on_first_byte=None, avoid_ips=None, **kw
            ):
                ip, _ = pool.acquire(avoid=avoid_ips or ())
                try:
                    if on_start:
                        on_start(ip, True)
                    if on_first_byte:
                        on_first_byte()
                    calls.append((kind, ip, bool(avoid_ips)))
                    if kind == "img":
                        time.sleep(0.25)
                    (raw / f"{key}_N1_{kind}.fits").write_bytes(b"ok")
                finally:
                    pool.release(ip, ok=True, elapsed=0.25)

            with (
                patch.object(ca, "ROOT", root),
                patch.object(ca, "RAW", raw),
                patch.object(ca, "HEDGE_STREAM", 0.05),
                patch.object(ca, "HEDGE_HDUS", 0.05),
                patch.object(ca, "ArchivePool", lambda per_host=8: ArchivePool(ips=["10.0.0.1", "10.0.0.2"], per_host=per_host)),
                patch.object(ca.Field, "retrieve", fake_retrieve),
            ):
                ca.fetch(plan)

            img_calls = [c for c in calls if c[0] == "img"]
            self.assertEqual(len(img_calls), 1)

    def test_select_pipe_fillers(self):
        # 30 img jobs with max_hdu=12 (not covered by should_stream max_extra=2), 24 workers
        jobs = [
            (f"exp_{k:02d}", "img", f"m{k}", [(10, "N10"), (12, "N12")])
            for k in range(30)
        ]
        # 12 * 5.3 = 63.6 MB each -> budget 130 MB fits 2 jobs
        fillers = ca.select_pipe_fillers(jobs, workers=24, max_hdu=18, budget_mb=130.0)
        self.assertEqual(len(fillers), 2)
        # When n_img <= workers, no pipe fillers needed
        self.assertEqual(ca.select_pipe_fillers(jobs[:20], workers=24), set())
        # When all max_hdu > 18, no pipe fillers
        high = [(f"exp_{k:02d}", "img", f"m{k}", [(30, "S1"), (32, "S2")]) for k in range(30)]
        self.assertEqual(ca.select_pipe_fillers(high, workers=24), set())

    def test_hedge_preempts_queued_dqm_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            plan = [
                ["exp_01", {"md5sum": "m1"}, {"md5sum": "d1"}, [[1, "N1"]]],
                ["exp_02", {"md5sum": "m2"}, {"md5sum": "d2"}, [[1, "N1"]]],
            ]
            calls = []
            done_count = []

            def fake_retrieve(
                self_field, key, kind, md5, want, pool=None, cancel=None,
                on_start=None, avoid_ips=None, **kw
            ):
                ip, _ = pool.acquire(avoid=avoid_ips or ())
                try:
                    if on_start:
                        on_start(ip, False)
                    calls.append((key, kind, bool(avoid_ips)))
                    if key == "exp_01" and kind == "img" and not avoid_ips:
                        cancel.wait(timeout=5.0)
                        return
                    if key == "exp_02" and kind == "img":
                        time.sleep(0.08)
                    (raw / f"{key}_N1_{kind}.fits").write_bytes(b"ok")
                finally:
                    pool.release(ip, ok=True, elapsed=0.05)

            with (
                patch.object(ca, "ROOT", root),
                patch.object(ca, "RAW", raw),
                patch.object(ca, "WORKERS", 2),
                patch.object(ca, "HEDGE_STREAM", 0.05),
                patch.object(ca, "HEDGE_HDUS", 0.05),
                patch.object(
                    ca,
                    "ArchivePool",
                    lambda per_host=8: ArchivePool(ips=["10.0.0.1", "10.0.0.2"], per_host=2),
                ),
                patch.object(ca.Field, "retrieve", fake_retrieve),
            ):
                ca.fetch(plan, on_done=lambda: done_count.append(1))

            self.assertEqual(len(done_count), 4)
            hedge_idx = calls.index(("exp_01", "img", True))
            first_dqm_idx = next(i for i, c in enumerate(calls) if c[1] == "dqm")
            self.assertLess(hedge_idx, first_dqm_idx)

    def test_single_img_job_can_hedge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            (raw / "exp_01_N1_dqm.fits").write_bytes(b"cached")
            plan = [["exp_01", {"md5sum": "m1"}, {"md5sum": "d1"}, [[1, "N1"]]]]
            calls = []

            def fake_retrieve(
                self_field, key, kind, md5, want, pool=None, cancel=None,
                on_start=None, avoid_ips=None, **kw
            ):
                ip, _ = pool.acquire(avoid=avoid_ips or ())
                try:
                    if on_start:
                        on_start(ip, False)
                    calls.append((key, kind, ip, bool(avoid_ips)))
                    if not avoid_ips:
                        cancel.wait(timeout=5.0)
                        return
                    (raw / f"{key}_N1_{kind}.fits").write_bytes(b"ok")
                finally:
                    pool.release(ip, ok=True, elapsed=0.05)

            with (
                patch.object(ca, "ROOT", root),
                patch.object(ca, "RAW", raw),
                patch.object(ca, "HEDGE_STREAM", 0.05),
                patch.object(ca, "HEDGE_HDUS", 0.05),
                patch.object(
                    ca,
                    "ArchivePool",
                    lambda per_host=8: ArchivePool(ips=["10.0.0.1", "10.0.0.2"], per_host=2),
                ),
                patch.object(ca.Field, "retrieve", fake_retrieve),
            ):
                ca.fetch(plan)

            self.assertEqual(len(calls), 2)
            self.assertNotEqual(calls[0][2], calls[1][2])
            self.assertTrue((raw / "exp_01_N1_img.fits").exists())


if __name__ == "__main__":
    unittest.main()
