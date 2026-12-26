"""Cache the E1 public exposure inventory, headers, and selected HDUs locally."""

from collections import deque
import concurrent.futures as cf
import json
import math
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
import validation_data as vd
from archive_pool import ArchivePool
from ccd_download import CcdDownload
from fits_stream import should_stream
from zero_points import star_lists_for

ROOT = Path("data/decam_single_season/cross_season")
RAW = ROOT / "raw"
CACHE = Path("data/decam_single_season/candidate_a")
# Each archive server allows 8 clean concurrent connections across 3 DNS-balanced servers.
# ArchivePool pins sessions across all resolved IPs with a per-IP cap (default 8).
PER_HOST = int(os.getenv("ARCHIVE_PER_HOST", "8"))
WORKERS = int(os.getenv("ARCHIVE_WORKERS", "24"))
# Server-side ?hdus= staging takes ~30s regardless of HDU count; avoid small chunks.
CHUNK = int(os.getenv("ARCHIVE_CHUNK", "16"))
HEDGE_STREAM = float(os.getenv("ARCHIVE_HEDGE_STREAM", "30"))
HEDGE_HDUS = float(os.getenv("ARCHIVE_HEDGE_HDUS", "75"))
HEDGE_MIN_RATE = float(os.getenv("ARCHIVE_HEDGE_RATE", "450000"))


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    part = path.with_suffix(".part")
    part.write_text(json.dumps(obj, indent=1, allow_nan=False))
    part.replace(path)


def inventory():
    RAW.mkdir(exist_ok=True, parents=True)
    vd.RAW = RAW
    rows = []
    for folder in ["seasons", "august"]:
        for row in read(CACHE / folder / "plan.json"):
            key = row[0]
            for src in (CACHE / folder).glob(key + "_*"):
                dst = RAW / src.name
                if not dst.exists() and src.suffix in (".fits", ".json"):
                    dst.symlink_to(src.resolve())
            rows.append(row)
    masks = {
        Path(r["archive_filename"]).name.replace("_ood_", "_ooi_"): r
        for r in read(CACHE / "dqmask.json")
    }
    extra = {}
    for im in sorted(read(CACHE / "image.json"), key=lambda i: i["archive_filename"]):
        name = Path(im["archive_filename"]).name
        day = name[4:10]
        if name not in masks or im["ifilter"][0] not in "riz":
            continue
        if day not in [
            "141004",
            "141013",
            "141019",
            "141027",
            "141112",
            "141119",
            "141201",
            "141211",
            "180911",
            "181010",
            "181109",
            "181128",
        ]:
            continue
        key = name.split("_ooi_")[0]
        extra[key] = (key, im, masks[name])
    if extra:
        with ArchivePool(per_host=PER_HOST) as pool:
            n_workers = max(1, min(WORKERS, pool.capacity, len(extra)))

            def get_header(entry):
                ip, session = pool.acquire()
                ok = False
                try:
                    res = vd.header(entry, session=session)
                    ok = True
                    return res
                finally:
                    pool.release(ip, ok=ok)

            with cf.ThreadPoolExecutor(n_workers) as exec_pool:
                for r in exec_pool.map(get_header, extra.values()):
                    if r:
                        rows.append(r)
    assert len(set(r[0] for r in rows)) == len(rows)
    good = []
    for key, im, mk, _ in rows:
        hdr = read(RAW / f"{key}_hdr.json")
        if np.median([h["FWHM"] for h in hdr[1:] if h.get("FWHM")]) * 0.263 <= 1.6:
            good.append([key, im, mk, []])
    save(ROOT / "inventory.json", sorted(good))
    print(len(good), "exposures", flush=True)


def build_jobs(plan, raw, chunk=None, workers=None, priority=None):
    """Build LPT-ordered archive requests, avoiding small chunks unless exposures < workers."""
    chunk = CHUNK if chunk is None else max(1, int(chunk))
    workers = WORKERS if workers is None else max(1, int(workers))
    priority_set = set(priority) if priority else set()
    raw = Path(raw)

    missing_img = []
    missing_dqm = []
    for key, im, mk, want in plan:
        for kind, meta, bucket in (("img", im, missing_img), ("dqm", mk, missing_dqm)):
            if meta is None:
                continue
            need = [w for w in want if not (raw / f"{key}_{w[1]}_{kind}.fits").exists()]
            if need:
                bucket.append((key, kind, meta["md5sum"], need))

    n_img_exps = len(missing_img)
    total_img_ccds = sum(len(need) for _, _, _, need in missing_img)
    if 0 < n_img_exps < workers:
        img_chunk = min(chunk, max(4, math.ceil(total_img_ccds / workers)))
    else:
        img_chunk = chunk

    stream_extra = int(os.getenv("ARCHIVE_STREAM_EXTRA", "2"))
    stream_min = int(os.getenv("ARCHIVE_STREAM_MIN_CCDS", "8"))
    stream_ratio = float(os.getenv("ARCHIVE_STREAM_RATIO", "2.5"))
    jobs = []
    for key, kind, md5, need in missing_img:
        if should_stream(
            kind, need, max_extra=stream_extra, min_ccds=stream_min, max_ratio=stream_ratio
        ):
            jobs.append((key, kind, md5, need))
        else:
            for i in range(0, len(need), img_chunk):
                jobs.append((key, kind, md5, need[i : i + img_chunk]))
    for key, kind, md5, need in missing_dqm:
        jobs.append((key, kind, md5, need))

    def sort_key(job):
        key, kind, _, sub = job
        tier = (
            0
            if priority_set
            and any(f"{key}_{ext}_{kind}.fits" in priority_set for _, ext in sub)
            else 1
        )
        return (tier, kind != "img", -len(sub), key)

    jobs.sort(key=sort_key)
    return jobs


def select_pipe_fillers(jobs, workers, max_hdu=18, budget_mb=130.0):
    """Pick a few low-HDU img jobs to stream at t=0, filling the dead ?hdus= TTFB gap."""
    img_indices = [i for i, j in enumerate(jobs) if j[1] == "img"]
    if len(img_indices) <= workers:
        return set()
    stream_extra = int(os.getenv("ARCHIVE_STREAM_EXTRA", "2"))
    stream_min = int(os.getenv("ARCHIVE_STREAM_MIN_CCDS", "8"))
    stream_ratio = float(os.getenv("ARCHIVE_STREAM_RATIO", "2.5"))
    candidates = []
    for idx in img_indices:
        _, kind, _, want = jobs[idx]
        if should_stream(
            kind, want, max_extra=stream_extra, min_ccds=stream_min, max_ratio=stream_ratio
        ):
            continue
        mh = max(int(h) for h, _ in want)
        if mh <= max_hdu:
            candidates.append((mh, idx))
    candidates.sort()
    picked = set()
    used_mb = 0.0
    max_pick = max(1, workers // 4)
    for mh, idx in candidates:
        est = mh * 5.3
        if len(picked) >= max_pick or used_mb + est > budget_mb:
            break
        picked.add(idx)
        used_mb += est
    return picked


MODAL_THRESHOLD = 1_000_000_000


def modal_jobs(plan, raw):
    """Pass only public file identifiers and missing CCDs to workers."""
    jobs = []
    for key, im, mk, want in plan:
        for kind, meta in (("img", im), ("dqm", mk)):
            if meta is None:
                continue
            need = [[int(i), e] for i, e in want if not (Path(raw) / f"{key}_{e}_{kind}.fits").is_file()]
            if need:
                jobs.append([key, kind, meta["md5sum"], meta.get("filesize"), need])
    return jobs


def archive_bytes(jobs):
    """Estimate archive payload using the worker's actual whole-file or HDU selection."""
    from modal_ccds import mode_of

    total = 0
    for job in jobs:
        _, kind, _, size, want = job
        if mode_of(job) == "whole":
            total += size or 60 * (5_300_000 if kind == "img" else 140_000)
        else:
            per_ccd = math.ceil(size / 60) if size else (5_300_000 if kind == "img" else 140_000)
            total += len(want) * per_ccd
    return total


def modal_fetch(jobs, raw):
    from modal_ccds import validate

    validate(jobs)
    script = Path(__file__).with_name("modal_ccds.py")
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
        json.dump(jobs, f)
        f.flush()
        subprocess.run(["uv", "run", "--no-project", "--with", "modal==1.6.3", "python", "-B",
                        str(script), f.name, str(raw)], check=True)


def fetch(plan, on_done=None, priority=None, *, total_bytes=0):
    """Fetch approved CCDs. For a split transfer pass its full size on every call. A plan entry is (key, image, mask,
    CCDs); give None for the image or the mask to leave it out."""
    plan = list(plan)
    jobs = modal_jobs(plan, RAW)
    if not jobs:
        return
    with star_lists_for([RAW]):
        _fetch_images(plan, jobs, on_done, priority, total_bytes)


def _fetch_images(plan, jobs, on_done, priority, total_bytes):
    estimate = max(total_bytes, archive_bytes(jobs))
    if estimate > MODAL_THRESHOLD:
        print(f"NOIRLab via Modal, {len(jobs)} files, estimated scope {estimate / 1e9:.3f} GB", flush=True)
        if priority:
            preferred = set(priority)
            jobs.sort(key=lambda j: not any(f"{j[0]}_{e}_{j[1]}.fits" in preferred for _, e in j[4]))
        modal_fetch(jobs, RAW)
        missing = modal_jobs(plan, RAW)
        if missing:
            raise RuntimeError(f"Modal left {len(missing)} files incomplete. Resume the same transfer through Modal.")
        if on_done is not None:
            for _ in jobs:
                on_done()
        return
    _fetch_direct(plan, on_done, priority)


def _fetch_direct(plan, on_done, priority):
    download = CcdDownload(ROOT, RAW)
    with ArchivePool(per_host=PER_HOST) as pool:
        cap = max(1, min(WORKERS, pool.capacity))
        jobs = build_jobs(plan, RAW, chunk=CHUNK, workers=cap, priority=priority)
        if not jobs:
            return
        n_workers = max(1, min(cap, len(jobs) + (1 if len(pool.ips) > 1 else 0)))
        fillers = select_pipe_fillers(jobs, min(cap, len(jobs)))
        print(
            f"{len(jobs)} archive requests ({n_workers} workers across {len(pool.ips)} server(s))",
            flush=True,
        )
        states = {}
        active_futs = {}
        pending = deque(range(len(jobs)))
        completed = 0
        with cf.ThreadPoolExecutor(n_workers) as exec_pool:
            for jid, job in enumerate(jobs):
                states[jid] = dict(
                    job=job,
                    started=None,
                    ip=None,
                    use_stream=False,
                    got_first_byte=False,
                    first_byte_at=None,
                    bytes_read=0,
                    total_bytes=0,
                    cancel=threading.Event(),
                    hedged=False,
                    done=False,
                    futs=set(),
                )

            def make_on_start(state):
                def _on_start(ip, use_stream):
                    if state["started"] is None:
                        state["started"] = time.monotonic()
                        state["ip"] = ip
                        state["use_stream"] = use_stream

                return _on_start

            def make_on_first_byte(state):
                def _on_first_byte():
                    if not state["got_first_byte"]:
                        state["got_first_byte"] = True
                        state["first_byte_at"] = time.monotonic()

                return _on_first_byte

            def make_on_progress(state):
                def _on_progress(got, total):
                    state["bytes_read"] = got
                    if total:
                        state["total_bytes"] = total

                return _on_progress

            def submit_job(jid):
                st = states[jid]
                fut = exec_pool.submit(
                    download.retrieve,
                    *st["job"],
                    pool=pool,
                    cancel=st["cancel"],
                    on_start=make_on_start(st),
                    on_first_byte=make_on_first_byte(st),
                    on_progress=make_on_progress(st),
                    force_stream=(jid in fillers),
                )
                st["futs"].add(fut)
                active_futs[fut] = jid

            def maybe_fill_slots():
                while len(active_futs) < n_workers:
                    if pending and jobs[pending[0]][1] == "img":
                        submit_job(pending.popleft())
                        continue
                    hedged_one = False
                    if len(pool.ips) > 1 and not any(
                        jobs[j][1] == "img" for j in pending
                    ):
                        now = time.monotonic()
                        for jid, st in states.items():
                            if (
                                st["done"]
                                or st["hedged"]
                                or st["job"][1] != "img"
                                or st["started"] is None
                                or st["ip"] is None
                            ):
                                continue
                            if not st["got_first_byte"]:
                                thresh = HEDGE_STREAM if st["use_stream"] else HEDGE_HDUS
                                should_hedge = (now - st["started"]) >= thresh
                            else:
                                xfer_dt = now - (st["first_byte_at"] or st["started"])
                                rate = st["bytes_read"] / max(xfer_dt, 1e-6)
                                rem = max(0, st["total_bytes"] - st["bytes_read"])
                                should_hedge = (
                                    xfer_dt >= 15.0
                                    and rate < HEDGE_MIN_RATE
                                    and rem > 0
                                    and (rem / max(rate, 1.0)) > 25.0
                                )
                            if should_hedge and pool.has_idle(avoid={st["ip"]}):
                                st["hedged"] = True
                                hfut = exec_pool.submit(
                                    download.retrieve,
                                    *st["job"],
                                    pool=pool,
                                    cancel=st["cancel"],
                                    avoid_ips={st["ip"]},
                                )
                                st["futs"].add(hfut)
                                active_futs[hfut] = jid
                                hedged_one = True
                                break
                    if hedged_one:
                        continue
                    if pending:
                        submit_job(pending.popleft())
                        continue
                    break

            maybe_fill_slots()
            while completed < len(jobs):
                done_set, _ = cf.wait(
                    active_futs, timeout=2.0, return_when=cf.FIRST_COMPLETED
                )
                for fut in done_set:
                    jid = active_futs.pop(fut)
                    st = states[jid]
                    st["futs"].discard(fut)
                    if st["done"]:
                        continue
                    if fut.exception() is not None and st["futs"]:
                        continue
                    fut.result()
                    st["done"] = True
                    st["cancel"].set()
                    completed += 1
                    if on_done is not None:
                        on_done()
                    if completed % 8 == 0:
                        print(completed, "complete", flush=True)
                maybe_fill_slots()


if __name__ == "__main__":
    inventory()
