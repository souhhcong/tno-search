"""Download chosen CCDs of one archive exposure, keeping each extension's original compressed bytes."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time

import requests
from astropy.io import fits
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from fits_stream import StreamCancelled, extract_stream, should_stream

API = "https://astroarchive.noirlab.edu/api"
RESERVE = 22_000_000_000
LOCK = threading.Lock()


class DamagedFile(ValueError):
    """A whole file failed its check twice. Nothing was saved."""


class CcdDownload:
    """Saves CCDs in raw and appends one line per request to root/events.jsonl."""

    def __init__(self, root, raw):
        self.root, self.raw = Path(root), Path(raw)
        self.start = time.time()

    def log(self, **event):
        event["t"] = round(time.time(), 2)
        with LOCK, (self.root/"events.jsonl").open("a") as f:
            f.write(json.dumps(event)+"\n")

    def path(self, key, ext, kind):
        return self.raw/f"{key}_{ext}_{kind}.fits"

    def retrieve(
        self,
        key,
        kind,
        md5,
        want,
        pool=None,
        cancel=None,
        on_start=None,
        on_first_byte=None,
        on_progress=None,
        force_hdus=False,
        force_stream=False,
        avoid_ips=None,
        verify_md5=False,
    ):
        """Preserve the original compressed bytes of each extension."""
        if shutil.disk_usage(".").free < RESERVE:
            raise RuntimeError("disk reserve reached")
        stream_extra = int(os.getenv("ARCHIVE_STREAM_EXTRA", "2"))
        stream_min = int(os.getenv("ARCHIVE_STREAM_MIN_CCDS", "8"))
        stream_ratio = float(os.getenv("ARCHIVE_STREAM_RATIO", "2.5"))
        use_stream = False if force_hdus else (
            True
            if (force_stream and kind in ("img", "dqm") and want)
            else should_stream(
                kind, want, max_extra=stream_extra, min_ccds=stream_min, max_ratio=stream_ratio
            )
        )
        is_md5 = (
            isinstance(md5, str)
            and len(md5) == 32
            and all(c in "0123456789abcdefABCDEF" for c in md5)
        )
        max_hdu = max((int(i) for i, _ in want), default=0)
        verify_full = bool(
            is_md5
            and (
                verify_md5
                or os.getenv("ARCHIVE_VERIFY_MD5") == "1"
                or kind == "dqm"
                or max_hdu >= 50
            )
        )
        failed_ips = set(avoid_ips) if avoid_ips else set()
        bad = 0
        for attempt in range(6):
            if cancel is not None and cancel.is_set():
                return
            t0 = time.time()
            ip, session = (pool.acquire(avoid=failed_ips) if pool is not None else (None, None))
            ok = False
            throttled = False
            mode = "stream" if use_stream else "hdus"
            try:
                if cancel is not None and cancel.is_set():
                    return
                if on_start is not None:
                    on_start(ip, use_stream)
                getter = session.get if session is not None else requests.get
                if use_stream:
                    url = f"{API}/retrieve/{md5}/"
                    headers = None if verify_full else {"Connection": "close"}
                    timeout = (10, 45) if attempt == 0 else (10, 60)
                else:
                    url = f"{API}/retrieve/{md5}/?hdus=" + ",".join(str(i) for i, _ in want)
                    headers = None
                    if kind == "dqm":
                        timeout = (10, 60) if attempt == 0 else (10, 90)
                    else:
                        timeout = (10, 120) if attempt == 0 else (10, 150)
                if use_stream:
                    r = getter(url, stream=True, timeout=timeout, headers=headers)
                    stream_ok = False
                    try:
                        r.raise_for_status()
                        first = time.time()-t0
                        if on_first_byte is not None:
                            on_first_byte()
                        if verify_full:
                            est_total = int(r.headers.get("Content-Length") or 0) or (
                                61 * 5_300_000 if kind == "img" else 7_000_000
                            )
                        else:
                            est_total = max_hdu * 5_300_000
                        cb = (lambda b: on_progress(b, est_total)) if on_progress is not None else None
                        size = extract_stream(
                            r.iter_content(1 << 18),
                            want,
                            lambda ext: self.path(key, ext, kind),
                            cancel=cancel,
                            on_bytes=cb,
                            expected_md5=(md5 if verify_full else None),
                            verify_full=verify_full,
                        )
                        stream_ok = True
                    finally:
                        if not (verify_full and stream_ok):
                            conn = getattr(r.raw, "_connection", None)
                            if conn is not None:
                                conn.close()
                        r.close()
                else:
                    with tempfile.NamedTemporaryFile(dir=self.raw, prefix="tmp") as tmp:
                        with getter(url, stream=True, timeout=timeout) as r:
                            r.raise_for_status()
                            first = time.time()-t0
                            if on_first_byte is not None:
                                on_first_byte()
                            total_bytes = int(r.headers.get("Content-Length") or 0)
                            got_bytes = 0
                            for block in r.iter_content(1 << 18):
                                if cancel is not None and cancel.is_set():
                                    raise StreamCancelled()
                                tmp.write(block)
                                got_bytes += len(block)
                                if on_progress is not None:
                                    on_progress(got_bytes, total_bytes)
                        tmp.flush()
                        size = tmp.tell()
                        with fits.open(tmp.name, disable_image_compression=True) as hdus, open(tmp.name, "rb") as s:
                            if {h.name for h in hdus[1:]} != {ext for _, ext in want}:
                                raise ValueError(f"unexpected extensions for {key}")
                            primary = s.read(hdus.fileinfo(1)["hdrLoc"])
                            for i, h in enumerate(hdus[1:], 1):
                                info = hdus.fileinfo(i)
                                n = info["datLoc"]+info["datSpan"]-info["hdrLoc"]
                                s.seek(info["hdrLoc"])
                                data = s.read(n)
                                if len(data) != n:
                                    raise ValueError(f"truncated {key}")
                                out = self.path(key, h.name, kind)
                                part = out.with_name(f"{out.name}.{threading.get_ident()}.part")
                                try:
                                    part.write_bytes(primary+data)
                                    os.replace(part, out)
                                except BaseException:
                                    part.unlink(missing_ok=True)
                                    raise
                ok = True
                extra = dict(host=ip) if pool is not None else {}
                if use_stream and verify_full:
                    extra["verified"] = True
                self.log(stage="download", key=key, kind=kind, mode=mode, ccds=len(want), bytes=size,
                         start=round(t0, 2), wait=round(first, 2), retries=attempt, **extra)
                return
            except StreamCancelled:
                return
            except (OSError, ValueError) as ex:
                if cancel is not None and cancel.is_set():
                    return
                unreadable = use_stream and isinstance(ex, ValueError)
                truncated = "truncated FITS stream" in str(ex)
                if unreadable and verify_full:
                    # ?hdus= replies carry no checksum, so a checked request must never end there.
                    # A cut connection is retried. Anything else twice means the file itself is bad.
                    bad += not truncated
                elif unreadable and (not truncated or attempt >= 1):
                    use_stream = False
                if isinstance(ex, (requests.exceptions.ConnectionError, requests.exceptions.SSLError,
                                   requests.exceptions.Timeout)):
                    throttled = True
                elif isinstance(ex, requests.exceptions.HTTPError) and ex.response is not None:
                    throttled = ex.response.status_code in (429, 502, 503, 504)
                extra = dict(host=ip) if pool is not None else {}
                self.log(stage="download_error", key=key, kind=kind, mode=mode, error=repr(ex)[:300],
                         attempt=attempt, **extra)
                if bad == 2:
                    raise DamagedFile(f"{key} {kind} is damaged in the archive, nothing saved: {ex}") from ex
                if attempt == 5:
                    raise
                if pool is not None:
                    failed_ips.add(ip)
                    if len(failed_ips) < len(pool.ips):
                        delay = 1.0
                    else:
                        failed_ips.clear()
                        delay = min(20.0, 3.0*(attempt+1))
                else:
                    delay = 10*(attempt+1)
            finally:
                if pool is not None:
                    pool.release(ip, ok=ok, throttled=throttled, elapsed=(time.time()-t0 if ok else None))
            time.sleep(delay)
