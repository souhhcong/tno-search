# /// script
# requires-python = ">=3.11"
# dependencies = ["modal==1.6.3"]
# ///
"""Fetch DECam CCDs through Modal workers in US West, then to this Mac.

    uv run --no-project --with modal==1.6.3 python -B scripts/common/modal_ccds.py JOBS.json RAW_DIR

JOBS.json is a list of [key, kind, md5, size, [[hdu, extname], ...]] (kind is img or dqm). Each CCD is written
to RAW_DIR/{key}_{extname}_{kind}.fits as the stored format: the archive's primary header and data followed by
the CCD's own compressed HDU, the same bytes the direct route writes.

For a header request use [key, "hdr", image_md5, null, []]. The worker returns RAW_DIR/{key}_hdr.json.
Match the returned exposure number to the local catalogue before selecting CCDs.

Two ways to get a CCD, chosen per file:
- whole: when more than a third of its CCDs are wanted, or the file is under 64 MB (masks are about 7 MB). The whole file is read and checked against the
  archive's MD5, and the wanted CCDs are cut with this project's fits_stream.extract_stream.
- hdus: otherwise (images with few CCDs wanted). Only the wanted CCDs are asked for (?hdus=); the reply carries no whole-file checksum, so
  each CCD's data must match its own DATASUM (as colab_worker.stream_ccds). About 4x less archive load for a
  lead's path, but each request waits about 30 s while the archive prepares it, so more workers help.

Workers: pools of 8 probe the archive. Up to WORKERS_MAX with a median TCP connect time of 20 ms or less are
kept (one for whole files only), screening stops once the best is 10 ms or less, and after 4 pools it takes what
it has. Each worker keeps 8 requests open (the archive refuses more than about 9 from one address) and takes
jobs from one shared queue, so a slower worker simply does fewer. A file is bundled on the worker, two bundles
per Volume commit; the Mac pulls bundles 4 at a time while the workers continue, checks each CCD's MD5 and
writes it. The Volume is deleted at the end. A file failing its MD5 or a DATASUM twice is reported as damaged;
network errors are retried three times. The last stdout line is a JSON summary. Exit 0 when every job arrived,
1 when some did not, 2 when no worker qualified. Only exposure checksums reach the archive.

Another program can use the same workers to measure files instead of returning them: it gives `run` its own worker, one
that calls `worker` with its own `fetch` (scripts/south/marks_modal.py).
"""
import array
import hashlib
import http.client
import json
import math
import os
import queue
import re
import secrets
import shutil
import socket
import ssl
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

HOST = "astroarchive.noirlab.edu"
VOLUME = Path("/batch")
PARTS = Path("/tmp/parts")
STREAMS = 8  # requests open per worker
BATCH = 2  # bundles per Volume commit
MAC_PULLS = 4  # bundles pulled at once on the Mac
HDUS_UP_TO = 20  # of a DECam file's 60 CCDs: ask for only the wanted CCDs when this many or fewer are wanted
WHOLE_BELOW = 64_000_000  # bytes: smaller files (masks, about 7 MB) come whole; ?hdus= costs about 30 s of archive wait
WORKERS_MAX = 4
HDUS_JOBS_PER_WORKER = 12
EXTRACTOR = Path(__file__).with_name("fits_stream.py")


def validate(jobs):
    seen = set()
    for key, kind, md5, size, want in jobs:
        if not re.fullmatch(r"c4d_\d{6}_\d{6}", key) or kind not in ("img", "dqm", "hdr") or (key, kind) in seen:
            raise ValueError(f"bad or repeated job {key} {kind}")
        if not re.fullmatch("[a-f0-9]{32}", md5) or (size is not None and (type(size) is not int or size <= 0)):
            raise ValueError(f"bad checksum or size for {key} {kind}")
        if kind == "hdr":
            if want != [] or size is not None:
                raise ValueError(f"bad header job {key}")
        elif not want or any(type(i) is not int or i < 1 or not re.fullmatch(r"[NS]\d{1,2}", e) for i, e in want):
            raise ValueError(f"bad CCD list for {key} {kind}")
        if len({e for _, e in want}) != len(want) or len({i for i, _ in want}) != len(want):
            raise ValueError(f"repeated CCD in {key} {kind}")
        seen.add((key, kind))
    return jobs


def job_id(job):
    return f"{job[0]}_{job[1]}"


def mode_of(job):
    if job[1] == "hdr":
        return "header"
    small = job[3] is not None and job[3] <= WHOLE_BELOW
    return "hdus" if len(job[4]) <= HDUS_UP_TO and not small else "whole"


def order(jobs):
    """Longest first: per-CCD requests (archive wait), then large whole files, then small ones to fill the tail."""
    return sorted(jobs, key=lambda j: (mode_of(j) != "hdus", -(j[3] or 0)))


def workers_for(jobs):
    n = sum(mode_of(j) != "whole" for j in jobs)
    return 1 if n == 0 else max(1, min(WORKERS_MAX, math.ceil(n / HDUS_JOBS_PER_WORKER)))


# ---------------------------------------------------------------- worker side (runs on Modal)

def probe(index, context):
    report = dict(worker=index, cloud=os.getenv("MODAL_CLOUD_PROVIDER"), region=os.getenv("MODAL_REGION"), connect={})
    try:
        ips = sorted({a[4][0] for a in socket.getaddrinfo(HOST, 443, socket.AF_INET, socket.SOCK_STREAM)})
    except OSError:
        return report
    for ip in ips:
        try:
            start = time.monotonic()
            with socket.create_connection((ip, 443), timeout=5) as raw:
                ms = (time.monotonic() - start) * 1000
                with context.wrap_socket(raw, server_hostname=HOST) as conn:
                    conn.sendall(f"HEAD / HTTP/1.1\r\nHost: {HOST}\r\nUser-Agent: DECam-path-check/1.0\r\nConnection: close\r\n\r\n".encode())
                    with http.client.HTTPResponse(conn) as r:
                        r.begin()
                        if r.status in (403, 429, 503):
                            report["stop"] = r.status
                            break
                        if r.status == 200:
                            report["connect"][ip] = ms
        except (OSError, http.client.HTTPException):
            continue
    return report


def median_ms(report):
    """(median connect ms, fastest address) of a probe, or None when it reached fewer than two addresses."""
    if "stop" in report:
        raise RuntimeError(f"Archive HTTP {report['stop']}. No further attempts.")
    samples = report["connect"]
    if len(samples) < 2:
        return None
    return statistics.median(samples.values()), min(samples, key=samples.get)


def chunks_from(r, size=1 << 20):
    while chunk := r.read(size):
        yield chunk


def word_sum(data):
    """FITS DATASUM of data (a whole number of 4-byte words): 32-bit ones'-complement sum of big-endian words."""
    a = array.array("I")
    a.frombytes(data)
    if sys.byteorder == "little":
        a.byteswap()
    total = sum(a)
    while total >> 32:
        total = (total & 0xFFFFFFFF) + (total >> 32)
    return total


def datasum(hdr):
    for j in range(0, len(hdr), 80):
        card = hdr[j:j + 80]
        if card[:10] == b"DATASUM = ":
            m = re.match(rb"\s*'\s*(\d+)\s*'", card[10:])
            return int(m.group(1)) if m else None
    return None


def bundle_up(job, folder, files):
    """Concatenate a file's CCD files into one bundle. Returns (bundle, index of [name, offset, size, md5])."""
    bundle, index, offset = folder / f"{job_id(job)}.bundle", [], 0
    with bundle.open("wb") as out:
        for p in files:
            data = p.read_bytes()
            out.write(data)
            index.append([p.name, offset, len(data), hashlib.md5(data).hexdigest()])
            offset += len(data)
            p.unlink()
    return bundle, index


def cut(job, chunks, ns, folder):
    """Whole file: cut the wanted CCDs, check the whole file's MD5, bundle. Returns (bundle, index, bytes read)."""
    key, kind, md5, _, want = job
    folder.mkdir(parents=True, exist_ok=True)
    got = ns["extract_stream"](chunks, want, lambda ext: folder / f"{key}_{ext}_{kind}.fits", expected_md5=md5, verify_full=True)
    return (*bundle_up(job, folder, [folder / f"{key}_{e}_{kind}.fits" for _, e in want]), got)


def cut_hdus(job, chunks, ns, folder):
    """?hdus= reply: keep each wanted CCD as primary + extension when its data match its DATASUM.

    Raises ValueError when a CCD fails or lacks its DATASUM, or the reply is cut or holds other CCDs."""
    key, kind, _, _, want = job
    folder.mkdir(parents=True, exist_ok=True)
    reader = ns["_ChunkReader"](chunks)
    primary_hdr, meta0 = ns["read_header"](reader)
    span0 = ns["data_span"](meta0)
    primary = primary_hdr + (reader.read_exact(span0) if span0 else b"")
    names, files = {e for _, e in want}, []
    for _ in want:
        hdr, meta = ns["read_header"](reader)
        name = meta.get("EXTNAME")
        if name not in names or any(p.name.split("_")[3] == name for p in files):
            raise ValueError(f"unexpected CCD {name} in {key} {kind}")
        data = reader.read_exact(ns["data_span"](meta))
        if datasum(hdr) is None or datasum(hdr) != word_sum(data):
            raise ValueError(f"DATASUM mismatch: {key} {kind} {name}")
        p = folder / f"{key}_{name}_{kind}.fits"
        p.write_bytes(primary + hdr + data)
        files.append(p)
    try:
        reader.read_exact(1)
        raise ValueError(f"extra bytes after the CCDs of {key} {kind}")
    except ValueError as e:
        if "truncated" not in str(e):
            raise
    order = {e: i for i, e in want}
    files.sort(key=lambda p: order[p.name.split("_")[3]])
    return (*bundle_up(job, folder, files), reader.bytes_read)


def header_bundle(job, response, folder):
    data = response.read(1_000_001)
    if len(data) > 1_000_000:
        raise ValueError("oversized DECam header")
    headers = json.loads(data)
    if not isinstance(headers, list) or len(headers) < 2 or not headers[0].get("EXPNUM"):
        raise ValueError("invalid DECam header")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{job[0]}_hdr.json"
    path.write_bytes(data)
    return (*bundle_up(job, folder, [path]), len(data))


def fetch_one(job, ip, context, ns, times=None):
    """times, if given, receives [mode, seconds to the reply's headers, seconds in all]."""
    key, kind, md5, size, want = job
    t0 = time.monotonic()
    folder = PARTS / job_id(job)
    shutil.rmtree(folder, ignore_errors=True)  # left by a failed attempt
    mode = mode_of(job)
    hdus = mode == "hdus"
    path = f"/api/retrieve/{md5}/" + ("?hdus=" + ",".join(str(i) for i in sorted(i for i, _ in want)) if hdus else "")
    if mode == "header":
        path = f"/api/header/{md5}/?format=json"
    with socket.create_connection((ip, 443), timeout=90 if mode != "whole" else 60) as raw:
        with context.wrap_socket(raw, server_hostname=HOST) as conn:
            conn.sendall(f"GET {path} HTTP/1.1\r\nHost: {HOST}\r\nUser-Agent: DECam-download/1.0\r\nConnection: close\r\n\r\n".encode())
            with http.client.HTTPResponse(conn) as r:
                r.begin()
                if r.status != 200:
                    raise http.client.HTTPException(f"{key} {kind}: HTTP {r.status}")
                wait_s = time.monotonic() - t0
                if mode == "header":
                    out = header_bundle(job, r, folder)
                elif hdus:
                    out = cut_hdus(job, chunks_from(r), ns, folder)
                else:
                    if size is not None and r.getheader("Content-Length") not in (None, str(size)):
                        raise http.client.HTTPException(f"{key} {kind}: expected {size} bytes, got {r.getheader('Content-Length')}")
                    out = cut(job, chunks_from(r), ns, folder)
                if times is not None:
                    times.append([mode_of(job), round(wait_s, 2), round(time.monotonic() - t0, 2), out[2]])
                return out


def retrying(download, attempts=3, wait_s=5, retry_bytes=None):
    """Network errors and cut replies are retried; a second MD5 or DATASUM mismatch means the copy is damaged."""
    budget_lock = threading.Lock()

    def run(job):
        nonlocal retry_bytes
        mismatches = 0
        for attempt in range(1, attempts + 2):
            try:
                return download(job)
            except ValueError as e:
                bad = "mismatch" in str(e)
                mismatches += bad
                if mismatches >= 2 or attempt > attempts or not (bad or "truncated" in str(e)):
                    raise
                print(f"RETRY {job_id(job)} attempt={attempt} {e}", flush=True)
            except (OSError, http.client.HTTPException) as e:
                if attempt >= attempts:
                    raise
                print(f"RETRY {job_id(job)} attempt={attempt} {type(e).__name__}: {e}", flush=True)
            if retry_bytes is not None:
                # Charge the full file even for a partial reply. All first attempts are reserved on the Mac.
                with budget_lock:
                    if retry_bytes < job[3]:
                        raise RuntimeError("archive retry budget exhausted")
                    retry_bytes -= job[3]
            time.sleep(wait_s * attempt)
    return run


def drain(take, work, streams=STREAMS):
    """Run work on every job take() hands out, streams at a time, until take() returns None."""
    with ThreadPoolExecutor(streams) as pool:
        active = set()
        for _ in range(streams):
            j = take()
            if j is None:
                break
            active.add(pool.submit(work, j))
        while active:
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for f in done:
                f.result()
                j = take()
                if j is not None:
                    active.add(pool.submit(work, j))


def batch_folder(token, n):
    return f"{token[:8]}-b{n:05d}"


def worker(index, q, volume, extractor_src, retry_bytes=None, fetch=fetch_one):
    """`fetch` turns a job into (bundle, index, bytes read), as fetch_one does."""
    context = ssl.create_default_context()
    report = probe(index, context)
    token = secrets.token_hex(12)  # a replacement container never takes the original's assignment
    report["token"] = token
    q.put(report, partition=f"pool-{index // 8}")
    while True:
        command = q.get(partition=token, timeout=600)
        if command == "stop":
            return None
        if command == "hold":
            q.put(token, partition="ack-" + token)
            continue
        ip, work = command
        if ip not in report["connect"] or "stop" in report:
            raise ValueError("Unprobed archive address")
        ns = {"__name__": "fits_stream"}
        exec(extractor_src, ns)  # this project's own extractor, so the bytes match the direct route
        return campaign(index, token, work, volume, ip, context, q, ns, retry_bytes, fetch)


def campaign(index, token, work, volume, ip, context, q, ns, retry_bytes=None, fetch=fetch_one):
    start = time.monotonic()
    lock = threading.Lock()
    state = dict(batch=0, items=[], total=0, done=0, failed=[], commit_s=0.0, modes={"whole": 0, "hdus": 0, "header": 0})

    def take():
        try:
            return q.get(block=False, partition=work)
        except queue.Empty:
            return None

    def commit():
        if not state["items"]:
            return
        before = time.monotonic()
        volume.commit()
        state["commit_s"] += time.monotonic() - before
        q.put(dict(batch=state["batch"], items=state["items"]), partition="commit-" + token)
        state["batch"] += 1
        state["items"] = []

    times = []
    download = retrying(lambda j: fetch(j, ip, context, ns, times), retry_bytes=retry_bytes)

    def store(job):
        try:
            bundle, idx, got = download(job)
        except Exception as e:  # noqa: BLE001 - a damaged or unreachable file is reported; the rest continue
            with lock:
                state["failed"].append([job_id(job), f"{type(e).__name__}: {e}"[:300]])
                state["done"] += 1
            print(f"FAILED {job_id(job)} {type(e).__name__}: {e}", flush=True)
            return
        with lock:
            folder = VOLUME / batch_folder(token, state["batch"])
            folder.mkdir(exist_ok=True)
            shutil.move(bundle, folder / bundle.name)
            shutil.rmtree(bundle.parent, ignore_errors=True)
            state["total"] += got
            state["done"] += 1
            state["modes"][mode_of(job)] += 1
            state["items"].append([job_id(job), idx])
            if len(state["items"]) >= BATCH:
                commit()

    drain(take, store)
    downloaded = time.monotonic()
    with lock:
        commit()
    return dict(worker=index, token=token, ip=ip, done=state["done"], failed=state["failed"], archive_bytes=state["total"],
                archive_s=downloaded - start, modes=state["modes"], commit_s=state["commit_s"], batches=state["batch"], times=times)


# ---------------------------------------------------------------- Mac side

def unpack(bundle, index, raw):
    """Check each CCD of a bundle against the worker's MD5 and write it under raw. Returns bytes written."""
    total = 0
    with open(bundle, "rb") as f:
        for name, offset, size, md5 in index:
            f.seek(offset)
            data = f.read(size)
            if len(data) != size or hashlib.md5(data).hexdigest() != md5:
                raise ValueError(f"Mac verification failed: {name}")
            out = Path(raw) / name
            part = out.with_name(out.name + ".part")
            part.write_bytes(data)
            os.replace(part, out)
            total += size
    return total


class Retriever:
    """Pull each announced bundle while the workers continue, MAC_PULLS at a time."""

    def __init__(self, name, jobs, raw):
        self.name, self.raw = name, Path(raw)
        self.ids = {job_id(j) for j in jobs}
        self.tmp = Path(tempfile.mkdtemp(dir=self.raw, prefix="modal_"))
        self.done, self.bytes, self.announced = set(), 0, set()
        self.batches, self.expected, self.finished, self.error = {}, None, None, None
        self.abort = threading.Event()
        self.pool = ThreadPoolExecutor(MAC_PULLS)
        self.jobs, self.threads, self.volume = [], [], None
        self.lock = threading.Lock()
        self.pulls, self.selected = [], None  # (start, read end, written, bytes) per bundle

    def start(self, q, tokens):
        import modal

        self.volume = modal.Volume.from_name(self.name)
        for t in tokens:
            self.batches[t] = 0
            self.threads.append(threading.Thread(target=self.run, args=(q, t), daemon=True))
            self.threads[-1].start()

    def run(self, q, token, wait_s=600):
        try:
            while self.expected is None or self.batches[token] < self.expected[token]:
                if self.abort.is_set():
                    return
                with self.lock:
                    ready = [j for j in self.jobs if j.done()]
                for j in ready:
                    j.result()
                try:
                    message = q.get(partition="commit-" + token, timeout=5)
                except (queue.Empty, TimeoutError):
                    if self.expected is not None and time.monotonic() - self.finished > wait_s:
                        raise RuntimeError("A committed batch was never announced")
                    continue
                if message["batch"] != self.batches[token]:
                    raise RuntimeError(f"Batch {message['batch']} arrived out of order")
                folder = batch_folder(token, message["batch"])
                with self.lock:
                    for jid, idx in message["items"]:
                        if jid not in self.ids or jid in self.announced:
                            raise ValueError(f"Unexpected or repeated bundle: {jid}")
                        self.announced.add(jid)
                        self.jobs.append(self.pool.submit(self.pull, folder, jid, idx))
                self.batches[token] += 1
        except BaseException as e:  # noqa: BLE001
            self.error = e

    def pull(self, folder, jid, idx):
        if self.abort.is_set():
            return
        part = self.tmp / f"{jid}.bundle"
        t0 = time.monotonic()
        with part.open("wb") as f:
            self.volume.read_file_into_fileobj(f"/{folder}/{jid}.bundle", f)
        t1 = time.monotonic()
        n = unpack(part, idx, self.raw)
        part.unlink()
        with self.lock:
            self.done.add(jid)
            self.bytes += n
            self.pulls.append((t0, t1, time.monotonic(), n))
            print(f"MAC {jid} ccds={len(idx)} bytes={n}", flush=True)

    def finish(self, expected):
        self.finished = time.monotonic()
        self.expected = expected
        for t in self.threads:
            t.join()
        if self.error:
            raise self.error
        for j in self.jobs:
            j.result()

    def cleanup(self):
        self.abort.set()
        self.pool.shutdown(wait=True, cancel_futures=True)
        shutil.rmtree(self.tmp, ignore_errors=True)


def screen(remote, q, jobs, extractor_src, vol, retriever, want_workers, pools=20, max_ms=10.0, fallback_ms=20.0, settle_pools=4, retry_bytes=None):
    """Hold up to want_workers workers of 20 ms or less; stop once the best is 10 ms or less, or after settle_pools
    pools with at least one. Then all held workers share the jobs through one queue."""
    live, reports, held = {}, {}, {}  # held: index -> (ms, ip)

    def release(i):
        job = live.pop(i)
        held.pop(i, None)
        if i in reports:
            q.put("stop", partition=reports[i]["token"])
        else:
            job.cancel(terminate_containers=True)

    def hold(i):
        token = reports[i]["token"]
        q.put("hold", partition=token)
        try:
            return q.get(partition="ack-" + token, timeout=10) == token
        except (queue.Empty, TimeoutError):
            return False

    try:
        for pool in range(pools):
            indices = range(pool * 8, pool * 8 + 8)
            for i in indices:
                live[i] = remote.spawn(i, q, vol, extractor_src, retry_bytes)
            deadline, missing = time.monotonic() + 100, set(indices)
            while missing:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                try:
                    r = q.get(partition=f"pool-{pool}", timeout=left)
                except (queue.Empty, TimeoutError):
                    break
                if r["worker"] not in missing:
                    raise RuntimeError("Unexpected or replaced worker during screening")
                missing.remove(r["worker"])
                reports[r["worker"]] = r
            for i in missing:
                release(i)
            fresh = sorted((m[0], i, m[1]) for i in indices if i in live and (m := median_ms(reports[i])) and m[0] <= fallback_ms)
            for ms, i, ip in fresh:
                worst = max(held, key=lambda k: held[k][0], default=None)
                if len(held) < want_workers or ms < held[worst][0]:
                    if hold(i):
                        held[i] = (ms, ip)
                        if len(held) > want_workers:
                            release(worst)
                    else:
                        live.pop(i).cancel(terminate_containers=True)
            for i in [i for i in indices if i in live and i not in held]:
                release(i)
            best = min((v[0] for v in held.values()), default=None)
            print(f"POOL {pool + 1}: holding {len(held)} of {want_workers}, best {best and round(best, 2)} ms", flush=True)
            if held and ((len(held) >= want_workers and best <= max_ms) or pool + 1 >= settle_pools):
                break
        if not held:
            return None
        run = "work-" + secrets.token_hex(8)
        q.put_many(jobs, partition=run)
        tokens = [reports[i]["token"] for i in held]
        for i, (ms, ip) in held.items():
            q.put((ip, run), partition=reports[i]["token"])
        retriever.start(q, tokens)
        retriever.selected = time.monotonic()
        print("SELECTED " + ", ".join(f"{reports[i]['cloud']} {ms:.2f} ms" for i, (ms, _) in sorted(held.items(), key=lambda x: x[1])),
              flush=True)
        results = []
        for i in list(held):
            r = live[i].get(timeout=86400)
            r["returned"] = time.monotonic()
            if not r or r["token"] != reports[i]["token"]:
                raise RuntimeError("A worker changed or returned nothing")
            results.append(dict(r, median_ms=held[i][0], cloud=reports[i]["cloud"]))
            del live[i]
        if sum(r["done"] for r in results) != len(jobs):
            raise RuntimeError("Jobs were lost between the queue and the workers")
        retriever.finish({r["token"]: r["batches"] for r in results})
        return results
    finally:
        retriever.abort.set()
        for i in list(live):
            release(i)


def phases(start, retriever, results, end):
    """Where the wall time went, in seconds from the start."""
    p = sorted(retriever.pulls)
    if not p:
        return {}
    first, last = p[0][0], max(x[2] for x in p)
    reading = sum(x[1] - x[0] for x in p)
    return dict(workers_ready=round(retriever.selected - start, 1), first_pull=round(first - start, 1),
                archive_done=round(max(r["returned"] for r in results) - start, 1), last_written=round(last - start, 1),
                end=round(end - start, 1), mac_window_MB_s=round(sum(x[3] for x in p) / max(last - first, 1e-9) / 1e6, 1),
                read_MB_s_per_pull=round(sum(x[3] for x in p) / max(reading, 1e-9) / 1e6, 1),
                unpack_s=round(sum(x[2] - x[1] for x in p), 1), pulls_at_once=MAC_PULLS)


def timing(times):
    """Per mode: requests, median and slowest wait for the reply, median time in all, MB per request."""
    out = {}
    for mode in ("hdus", "whole", "header"):
        t = [x for x in times if x[0] == mode]
        if t:
            out[mode] = dict(n=len(t), wait_median=round(statistics.median(x[1] for x in t), 1), wait_max=round(max(x[1] for x in t), 1),
                             total_median=round(statistics.median(x[2] for x in t), 1),
                             MB=round(statistics.median(x[3] for x in t) / 1e6, 1))
    return out


def retry_budget(jobs, k):
    """Bytes the environment allows for retries, or None without a cap."""
    if "DECAM_WHOLE_BYTE_CAP" not in os.environ:
        return None
    if k != 1 or any(mode_of(j) != "whole" or not j[3] for j in jobs):
        raise ValueError("the whole-file cap requires one worker and known file sizes")
    left = int(os.environ["DECAM_WHOLE_BYTE_CAP"]) - sum(j[3] for j in jobs)
    if left < 0:
        raise ValueError("files exceed the archive byte cap")
    return left


def main(argv):
    jobs = order(validate(json.loads(Path(argv[0]).read_text())))
    k = workers_for(jobs)
    return run(jobs, Path(argv[1]), k, retry_budget(jobs, k), worker, cpu=1, memory=1024, timeout=86400)


def run(jobs, raw, k, retry_bytes, remote_worker, **resources):
    """Do the jobs on k workers and write what they return under raw. `retry_bytes` is for each worker."""
    import modal

    raw.mkdir(parents=True, exist_ok=True)
    name = "decam-ccds-" + secrets.token_hex(8)
    start = time.monotonic()
    subprocess.run([sys.executable, "-m", "modal", "volume", "create", name], check=True, capture_output=True)
    retriever = None
    try:
        vol = modal.Volume.from_name(name)
        retriever = Retriever(name, jobs, raw)
        app = modal.App("decam-ccds")
        remote = app.function(region="us-west", serialized=True, retries=0, max_containers=8 + k, single_use_containers=True,
                              volumes={str(VOLUME): vol}, **resources)(remote_worker)
        with modal.Queue.ephemeral() as q, app.run():
            results = screen(remote, q, jobs, EXTRACTOR.read_text(), vol, retriever, k, retry_bytes=retry_bytes)
        if results is None:
            print(json.dumps(dict(ok=False, reason="no worker within 20 ms")), flush=True)
            return 2
        missing = sorted({job_id(j) for j in jobs} - retriever.done)
        wall = time.monotonic() - start
        archive = sum(r["archive_bytes"] for r in results)
        summary = dict(ok=not missing, jobs=len(jobs), arrived=len(retriever.done), missing=missing,
                       failed=[f for r in results for f in r["failed"]], mac_bytes=retriever.bytes, archive_bytes=archive,
                       archive_MB_s=round(archive / max(max(r["archive_s"] for r in results), 1e-9) / 1e6, 1),
                       wall_s=round(wall, 1), mac_MB_s=round(retriever.bytes / wall / 1e6, 1),
                       workers=[dict(cloud=r["cloud"], ms=round(r["median_ms"], 2), done=r["done"], modes=r["modes"],
                                     archive_s=round(r["archive_s"], 1)) for r in results],
                       requests=timing([t for r in results for t in r["times"]]),
                       phases=phases(start, retriever, results, time.monotonic()))
        print(json.dumps(summary), flush=True)
        return 0 if not missing else 1
    finally:
        if retriever:
            retriever.cleanup()
        subprocess.run([sys.executable, "-m", "modal", "volume", "delete", name, "--yes"], capture_output=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
