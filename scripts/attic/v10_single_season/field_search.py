"""Search a complete DECam field: download, image preparation and search overlap.

The field is tiled with 10' boxes, the size used in the held-out tests. Every box runs the frozen
search code of an existing local run unchanged, with its own tangent point (only fields.py differs).
Downloads go region by region, so early boxes are searched while later regions are still arriving.

    .venv/bin/python -B scripts/common/field_search.py e1 --plan           # layout only, no download
    .venv/bin/python -B scripts/common/field_search.py e1 --limit 1        # reference box only
    .venv/bin/python -B scripts/common/field_search.py e1                  # whole field, resumes finished boxes

Output: data/common/field_runs/<field>/ (layout.json, tiles/<name>/, events.jsonl, summary.json).
Nightly maps are kept only for boxes with a peak above the cutoff. All peaks are unconfirmed.
"""
import argparse
import concurrent.futures as cf
import contextlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import warnings

import numpy as np
import requests
from astropy.io import fits
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from archive_pool import ArchivePool
from fits_stream import StreamCancelled, extract_stream, should_stream
from known_query import ccd_wcs
from s2_common import BOX_ARCMIN, D_MAX, D_MIN, V_ORB_MAX, offsets

API = "https://astroarchive.noirlab.edu/api"
# reference centre, window, existing plan with every CCD header, and the frozen code to run
SOURCES = {"e1": dict(ra=7.8744, dec=-43.0096, lo=57680., hi=57724., raw="data/decam_single_season/v5/e1/raw",
                      code="data/decam_single_season/search_runs/e1_measured/code")}
RESERVE = 22_000_000_000
MIN_NIGHTS = 5
LOCK = threading.Lock()
warnings.filterwarnings("ignore")


def footprint(ra0, dec0, mjds, ref, speed=V_ORB_MAX):
    """Same CCD selection box as scripts/decam_single_season/v2/acquire.py, one (low, high) per exposure."""
    ends = np.stack([offsets(mjds, ref, 1/d, ra0=ra0, dec0=dec0) for d in (D_MIN, D_MAX)])
    margin = (BOX_ARCMIN*30 + 30 + speed*np.abs(mjds-ref))[:, None]
    return ends.min(0)-margin, ends.max(0)+margin


def layout(src):
    raw = Path(src["raw"])
    plan = json.loads((raw/"plan.json").read_text())
    ref = (src["lo"]+src["hi"])/2
    mjds = np.array([im["mjd_obs"] for _, im, _, _ in plan])
    night = np.floor(mjds-.625).astype(int)
    ccds = []          # per exposure: (hdu, name, ra[5], dec[5])
    for key, *_ in plan:
        rows = []
        for i, h in enumerate(json.loads((raw/f"{key}_hdr.json").read_text())[1:], 1):
            w, nx, ny = ccd_wcs(h)
            ra, dec = w.all_pix2world([0, nx, 0, nx, nx/2], [0, 0, ny, ny, ny/2], 0)
            rows.append((i, h["EXTNAME"], ra, dec))
        ccds.append(rows)
    step = BOX_ARCMIN/60
    tiles = []
    for j in range(-8, 9):
        for i in range(-8, 9):
            dec0 = src["dec"]+j*step
            ra0 = src["ra"]+i*step/np.cos(np.radians(dec0))
            low, high = footprint(ra0, dec0, mjds, ref, src.get("speed", V_ORB_MAX))
            g = np.array([-240., 0., 240.])
            px, py = [a.ravel() for a in np.meshgrid(g, g)]
            seen = {}
            want = []
            for k, rows in enumerate(ccds):
                need = []
                for hdu, name, ra, dec in rows:
                    en = np.array([(ra-ra0)*np.cos(np.radians(dec0)), dec-dec0])*3600
                    if (en.max(1) > low[k]).all() and (en.min(1) < high[k]).all():
                        need.append([hdu, name])
                    inside = (px > en[0].min()) & (px < en[0].max()) & (py > en[1].min()) & (py < en[1].max())
                    if inside.any():
                        seen.setdefault(int(night[k]), np.zeros(len(px), bool))
                        seen[int(night[k])] |= inside
                want.append(need)
            nights = sum(seen.values(), np.zeros(len(px), int))
            if (nights >= MIN_NIGHTS).any():
                tiles.append(dict(name=f"t{i:+03d}{j:+03d}", i=i, j=j, ra=float(ra0), dec=float(dec0),
                                  want=want, predicted=float((nights >= MIN_NIGHTS).mean())))
    # Reference box first, then rows going back and forth so neighbours share CCDs.
    tiles.sort(key=lambda t: (t["i"] != 0 or t["j"] != 0, t["j"], t["i"]*(-1)**t["j"]))
    return plan, tiles


class DamagedFile(ValueError):
    """A whole file failed its check twice. Nothing was saved."""


class Field:
    def __init__(self, name, args):
        self.src, self.args = SOURCES[name], args
        self.root = Path("data/common/field_runs")/name
        self.raw = self.root/"raw"
        self.v9 = getattr(args, "v9", False)
        if self.v9:
            from v9_search import SOURCE
            self.src = dict(self.src, code=SOURCE, speed=np.sqrt(2)*0.01720209895*206264.806/D_MIN**1.5)
            self.root = Path("data/decam_single_season/v9/fields")/name
            self.root.mkdir(parents=True, exist_ok=True)
        self.raw.mkdir(parents=True, exist_ok=True)
        self.plan, self.tiles = layout(self.src)
        self.failed = []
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
        """Preserve the original compressed bytes of each extension, as in validation_download.py."""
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

    def ready(self, tile):
        return all(self.path(key, ext, kind).exists() for (key, *_), want in zip(self.plan, tile["want"])
                   for _, ext in want for kind in ("img", "dqm"))

    def sub(self, tile, step, params):
        folder = self.root/"tiles"/tile["name"]
        env = dict(os.environ, S2_THREADS="8", S2_PREP_THREADS="2", TMPDIR=str(Path("data/decam_single_season/v2/tmp").resolve()))
        t0 = time.time()
        with (folder/"seed_0"/f"{step}.log").open("w") as f:
            code = subprocess.run([sys.executable, "-B", str(folder/"code"/f"s2_{step}.py"), *params], env=env,
                                  stdout=f, stderr=subprocess.STDOUT).returncode
        self.log(stage=step, tile=tile["name"], start=round(t0, 2), ok=code == 0)
        if code:
            raise RuntimeError(f"{tile['name']} {step} exit {code}")

    def prepare(self, tile):
        folder = self.root/"tiles"/tile["name"]
        if folder.exists():       # unfinished attempt of this runner
            shutil.rmtree(folder)
        (folder/"raw").mkdir(parents=True)
        (folder/"code").mkdir()
        (folder/"seed_0").mkdir()
        plan = [[key, im, mk, want] for (key, im, mk, _), want in zip(self.plan, tile["want"]) if want]
        (folder/"raw/plan.json").write_text(json.dumps(plan, indent=1))
        for key, _, _, want in plan:
            for _, ext in want:
                for kind in ("img", "dqm"):
                    p = self.path(key, ext, kind)
                    (folder/"raw"/p.name).symlink_to(p.resolve())
        for p in Path(self.src["code"]).iterdir():
            if p.is_file() and p.name != "fields.py":
                shutil.copyfile(p, folder/"code"/p.name)
        config = (tile["ra"], tile["dec"], self.src["lo"], self.src["hi"], str(folder/"raw"))
        (folder/"code/fields.py").write_text(f"RA, DEC, LO, HI, RAW_DIR = {config!r}\nOUT = {str(folder)!r}\n")
        self.sub(tile, "process", ["--seed", "0", "--fakes", "0"])

    def search(self, tile):
        folder = self.root/"tiles"/tile["name"]
        arm = folder/"seed_0"
        maps = arm/"nightly.npz"
        with np.load(maps) as z:
            phi, pix = z["phi"], float(z["pix"])
            nights = len(z["mjd"])
        cy, cx = phi.shape[1]//2, phi.shape[2]//2
        half = int(BOX_ARCMIN*30/pix)
        covered = float(((phi[:, cy-half:cy+half, cx-half:cx+half] > 0).sum(0) >= MIN_NIGHTS).mean())
        del phi
        self.sub(tile, "stack", [str(maps)])
        self.sub(tile, "evaluate", [str(maps)])
        d = json.loads((arm/"candidates_wide_nightly.json").read_text())
        above = [p for p in d["candidates"] if p["score"] > d["threshold"]]
        extra = {}
        if self.v9:
            from v9_rank import rank
            (arm/"input.json").write_text(json.dumps(dict(field=tile["name"], tag="nightly",
                seed=0, config=[tile["ra"], tile["dec"]])))
            ranked = rank(arm, self.args.model) if above else []
            extra = dict(extended=sum(r["extended"] for r in ranked),
                         priority=sum(r["priority"] for r in ranked))
            if not above:
                maps.unlink()
        elif above:
            import survey_search
            survey_search.FIELDS[tile["name"]] = (tile["ra"], tile["dec"])
            survey_search.measure(arm, tile["name"], "nightly")
        else:
            maps.unlink()
        for p in arm.glob("best_snr_*.npy"):
            p.unlink()
        (folder/"done.json").write_text(json.dumps(dict(
            name=tile["name"], ra=tile["ra"], dec=tile["dec"], nights=nights, covered=covered, above=len(above),
            threshold=d["threshold"], null_max=d["null_max"], peaks=len(d["candidates"]),
            best=max((p["score"] for p in d["candidates"]), default=None), **extra)))

    def run(self):
        todo = [t for t in self.tiles[:self.args.limit or None]
                if not (self.root/"tiles"/t["name"]/"done.json").exists()]
        print(f"{len(todo)} of {len(self.tiles)} boxes to search", flush=True)
        # One request per exposure and region. Masks are small, so each is fetched complete.
        jobs, claimed = [], set()
        for first in range(0, len(todo), self.args.region):
            for k, (key, im, mk, _) in enumerate(self.plan):
                need = {tuple(w) for t in todo[first:first+self.args.region] for w in t["want"][k]}
                image = sorted(w for w in need if (k, w) not in claimed and not self.path(key, w[1], "img").exists())
                claimed |= {(k, w) for w in image}
                if image:
                    jobs.append((key, "img", im["md5sum"], image))
                mask = sorted(w for w in ({tuple(w) for t in todo for w in t["want"][k]} if not self.args.limit else need)
                              if (k, w, "m") not in claimed and not self.path(key, w[1], "dqm").exists())
                claimed |= {(k, w, "m") for w in mask}
                if mask:
                    jobs.append((key, "dqm", mk["md5sum"], mask))
        print(f"{len(jobs)} downloads", flush=True)
        self.log(stage="begin", boxes=len(todo), downloads=len(jobs))
        pool = ArchivePool(per_host=min(8, self.args.downloads)) if jobs else None
        with (pool if pool is not None else contextlib.nullcontext()), \
                cf.ThreadPoolExecutor(self.args.downloads) as net, cf.ThreadPoolExecutor(self.args.prep) as prep, \
                cf.ThreadPoolExecutor(1) as scan:
            fetch = [net.submit(self.retrieve, *j, pool=pool) for j in jobs]
            waiting, active = list(todo), {}
            finished = 0
            while waiting or active:
                # Keep only a short queue so that prepared maps cannot fill the disk.
                while len(active) < self.args.prep+2:
                    t = next((t for t in waiting if self.ready(t)), None)
                    if t is None:
                        break
                    waiting.remove(t)
                    active[prep.submit(self.prepare, t)] = (t, "prepare")
                if waiting and not active and all(f.done() for f in fetch):
                    if not any(self.ready(t) for t in waiting):
                        for t in waiting:
                            self.failed.append((t["name"], "images missing"))
                        break
                done, _ = cf.wait(active, timeout=2, return_when=cf.FIRST_COMPLETED) if active else (set(), None)
                if not active:
                    time.sleep(2)
                for f in done:
                    t, stage = active.pop(f)
                    try:
                        f.result()
                    except Exception as ex:
                        self.failed.append((t["name"], f"{stage}: {ex}"))
                        self.log(stage="failed", tile=t["name"], error=str(ex)[:300])
                        print("FAILED", t["name"], ex, flush=True)
                        continue
                    if stage == "prepare":
                        active[scan.submit(self.search, t)] = (t, "search")
                    else:
                        finished += 1
                        r = json.loads((self.root/"tiles"/t["name"]/"done.json").read_text())
                        print(f"{(time.time()-self.start)/60:5.1f} min  {finished}/{len(todo)} {t['name']} nights {r['nights']} "
                              f"covered {r['covered']:.2f} above cutoff {r['above']}  downloads "
                              f"{sum(x.done() for x in fetch)}/{len(fetch)}", flush=True)
            errors = [repr(f.exception()) for f in fetch if f.done() and f.exception()]
        self.log(stage="end")
        self.summary(errors)

    def summary(self, errors):
        rows = [json.loads(p.read_text()) for p in sorted((self.root/"tiles").glob("*/done.json"))]
        box = (BOX_ARCMIN/60)**2
        out = dict(boxes=len(self.tiles), searched=len(rows), failed=self.failed, download_errors=errors,
                   area_deg2=box*sum(r["covered"] for r in rows), above=sum(r["above"] for r in rows),
                   boxes_with_peaks=[r["name"] for r in rows if r["above"]], minutes=(time.time()-self.start)/60)
        if self.v9:
            out.update({key: sum(r[key] for r in rows) for key in ("extended","priority")})
        (self.root/"summary.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("field", choices=SOURCES)
    p.add_argument("--v9", action="store_true", help="experimental strict speeds, native masks and ranked review in data/decam_single_season/v9/fields")
    p.add_argument("--model", type=Path, default=Path("scripts/common/v9/model.json"))
    p.add_argument("--plan", action="store_true", help="print the layout and stop")
    p.add_argument("--limit", type=int, default=0, help="only the first N boxes (the reference box is first)")
    p.add_argument("--downloads", type=int, default=8)
    p.add_argument("--prep", type=int, default=2, help="boxes prepared at the same time")
    p.add_argument("--region", type=int, default=12, help="boxes per download region")
    args = p.parse_args()
    if args.v9 and not args.plan and not args.model.is_file():
        p.error("missing V9 classifier")
    f = Field(args.field, args)
    (f.root/"layout.json").write_text(json.dumps([{k: v for k, v in t.items() if k != "want"} for t in f.tiles], indent=1))
    if args.plan:
        ccds = {(k, w[0]) for t in f.tiles for k, want in enumerate(t["want"]) for w in want}
        print(len(f.tiles), "boxes,", len(f.plan), "exposures,", len(ccds), "CCD images, predicted area",
              round((BOX_ARCMIN/60)**2*sum(t["predicted"] for t in f.tiles), 2), "deg2")
        mine, old = f.tiles[0]["want"], [e[3] for e in f.plan]
        print("reference box first:", f.tiles[0]["name"], "same CCDs as the tested patch:", [sorted(w) for w in mine] == [sorted(w) for w in old])
        return
    f.run()
    if args.v9 and f.failed:
        raise SystemExit("V9 search has unfinished tiles, see summary.json")


if __name__ == "__main__":
    main()
