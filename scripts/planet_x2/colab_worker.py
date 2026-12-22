"""Fetch planned DECam fields from the NOIRLab archive straight into Google Drive. Runs inside Google Colab.

The notebook made by `colab_fetch.py notebook` copies this file and `common/fits_stream.py` into Colab with the plan;
`test_colab_fetch.py` tests everything here except the Drive calls, on this Mac and without transfers.

For each chunk of a field (one season, or part of one, at most ~20 GB):
1. ask the archive for the current instcal image and mask files of the planned exposures;
2. read every CCD's header from the archive's header service and keep the CCDs whose centre lies within keep_deg
   (+ half a CCD diagonal) of the field centre; fetch only those with ?hdus=, then the masks of the same CCDs. Each
   CCD's data must match its DATASUM. Each CCD is saved as the primary header plus the original compressed
   extension, the format of data/common/field_runs. (run(per_ccd=False) streams whole files and checks their MD5.)
3. pack the files of each CCD into one uncompressed tar, as drive_bundles.py does, and re-read it to check it;
4. upload each tar to tno-search/<folder>/<CCD>.tar with the Drive API. Only when Drive reports the same MD5 and size
   is the manifest (SHA-256 of each file, MD5 of the tar) written to tno-search/_manifests/<folder>/<CCD>.tar.json;
5. write _done.json for the chunk. A rerun skips finished chunks and redoes any chunk that was cut off.
Nothing is deleted on Drive. A damaged archive file (MD5 wrong twice) or one that could not be read in 8 tries
is skipped and listed in _done.json (damaged, unreachable), so one bad file does not stop a long run.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from fits_stream import _ChunkReader, data_span, read_header

API = "https://astroarchive.noirlab.edu/api"
ROOT_FOLDER = "tno-search"            # the folder the Mac's rclone remote tnodrive:tno-search points at
MANIFESTS = "_manifests"
CCD_HALF_DIAG = 0.17                  # deg, half the diagonal of a 2k x 4k DECam CCD
NAME = re.compile(r"^c4d_\d{6}_\d{6}(?:_([NS]\d+))?_(?:img|dqm)\.fits$")   # as drive_bundles.NAME
FIELDS = ["md5sum", "archive_filename", "ifilter", "exposure", "dateobs_center", "caldat", "ra_center", "dec_center"]
# An image centred within WHOLE_SEP of the field keeps most of its CCDs. Measured on Colab (21 December 2026):
# ?hdus= sends about 0.7-1 MB/s per request after a 15-30 s header lookup (61 CCDs took 464 s), a whole file
# 1.2-1.7 MB/s per stream. Whole wins above roughly half the CCDs, which a 2.2 deg wide exposure reaches inside
# about 1.3 deg of a field kept to 1.45 deg. stream_keep still keeps only the CCDs near(), so this sets speed only.
WHOLE_SEP = 1.2


class Damaged(ValueError):
    """An archive file that cannot be used: no CCD could be shown to be intact (see stream_keep)."""


class Mismatch(ValueError):
    """A whole stream arrived, but its MD5 is not the archive's record."""

    def __init__(self, want, got):
        super().__init__(f"MD5 mismatch: expected {want}, got {got}")
        self.got = got


class Unreachable(RuntimeError):
    """An archive file could not be read in any try (it can be slow to start sending). Skipped and listed."""


# archive records -----------------------------------------------------------------------------------------------

def find(session, prod, ra0, dec0, half, limit=50_000):
    """Instcal records of one product type with centres in a box around (ra0, dec0); RA wraps at 0/360."""
    w = half / max(np.cos(np.radians(dec0)), 0.05)
    spans = [(ra0 - w, ra0 + w)]
    if spans[0][0] < 0:
        spans = [(0, ra0 + w), (spans[0][0] + 360, 360)]
    elif spans[0][1] > 360:
        spans = [(ra0 - w, 360), (0, spans[0][1] - 360)]
    rows = []
    for lo, hi in spans:
        r = session.post(f"{API}/adv_search/find/?limit={limit}", json={
            "outfields": FIELDS,
            "search": [["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", prod],
                       ["ra_center", lo, hi], ["dec_center", dec0 - half, dec0 + half]]}, timeout=600)
        r.raise_for_status()
        got = r.json()[1:]
        if len(got) >= limit:
            raise RuntimeError(f"archive query hit its limit of {limit} rows")
        rows += got
    return rows


def choose(images, masks, keys):
    """The latest processing of each planned exposure and the mask of that same processing.

    Returns ({key: (image record, mask record)}, keys the archive no longer has, keys without a matching mask)."""
    want = set(keys)
    img = {}
    for r in sorted(images, key=lambda r: r["archive_filename"]):
        k = os.path.basename(r["archive_filename"]).split("_ooi_")[0]
        if k in want:
            img[k] = r
    dq = {os.path.basename(r["archive_filename"]): r for r in masks}
    out, nomask = {}, []
    for k, r in sorted(img.items()):
        m = dq.get(os.path.basename(r["archive_filename"]).replace("_ooi_", "_ood_"))
        if m is None:
            nomask.append(k)
        else:
            out[k] = (r, m)
    return out, sorted(want - set(img)), nomask


# streaming ----------------------------------------------------------------------------------------------------

class Reader(_ChunkReader):
    def at_end(self):
        try:
            self._fill(1)
            return False
        except ValueError:
            return True

    def copy_summed(self, n, fh=None, block=2880 * 1456):
        """Read n data bytes (a whole number of 2880-byte blocks), writing them to fh if given. Returns their FITS
        DATASUM: the 32-bit ones'-complement sum of the big-endian words."""
        total = 0
        while n:
            b = self.read_exact(min(block, n))
            total += int(np.frombuffer(b, ">u4").sum(dtype=np.uint64))
            if fh is not None:
                fh.write(b)
            n -= len(b)
        while total >> 32:
            total = (total & 0xFFFFFFFF) + (total >> 32)
        return total


def datasum(hdr: bytes):
    """The DATASUM keyword of a header, or None. (CHECKSUM is useless here: DECam headers were edited after it was
    written, so it fails in every file. DATASUM covers only the data and holds.)"""
    for j in range(0, len(hdr), 80):
        card = hdr[j:j + 80]
        if card[:10] == b"DATASUM = ":
            m = re.match(rb"\s*'\s*(\d+)\s*'", card[10:])
            return int(m.group(1)) if m else None
    return None


def ccd_centre(hdr: bytes):
    """Sky position of a CCD's centre from its (compressed) extension header; TAN, ignoring the small distortion."""
    from astropy.io import fits
    from astropy.wcs import WCS
    h = fits.Header.fromstring(hdr.decode("ascii", errors="replace"))
    nx, ny = h.get("ZNAXIS1", h.get("NAXIS1")), h.get("ZNAXIS2", h.get("NAXIS2"))
    w = fits.Header()
    w["CTYPE1"], w["CTYPE2"] = "RA---TAN", "DEC--TAN"
    for k in ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2"):
        w[k] = h[k]
    ra, dec = WCS(w).all_pix2world([[(nx + 1) / 2, (ny + 1) / 2]], 1)[0]
    return float(ra), float(dec)


def separation(ra1, dec1, ra2, dec2):
    a1, d1, a2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    c = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(a1 - a2)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def near(ra0, dec0, keep_deg):
    """Keep a CCD whose centre is within keep_deg plus half a CCD diagonal of the field centre."""
    def keep(name, hdr):
        try:
            ra, dec = ccd_centre(hdr)
        except KeyError:
            return False
        return separation(ra, dec, ra0, dec0) <= keep_deg + CCD_HALF_DIAG
    return keep


def stream_keep(chunks, md5, keep, path_for, salvage_md5=None):
    """Read a whole multi-extension FITS stream; save each extension that keep(EXTNAME, header) accepts as primary
    header + its original bytes. Files appear only after the whole stream has been read and checked.

    Returns (kept names, report). Each extension's data are summed and compared with its DATASUM keyword.
    - The MD5 matches the archive's record: every kept extension is saved, except one whose data fail a DATASUM it
      carries. report is None, or {"md5": None, "dropped": those, "bad": every failing extension}.
    - The MD5 is salvage_md5, the same wrong bytes an earlier try got, so the archive's own copy differs from its
      record: only kept extensions whose data match their DATASUM are saved, and report is {"md5": served MD5,
      "dropped": kept extensions not saved, "bad": every extension failing DATASUM}. This needs at least one
      failure. If every extension passes, the difference lies in a header, which no checksum covers: Damaged.
    - Any other MD5: Mismatch, and nothing is saved."""
    hasher = hashlib.md5()
    reader = Reader(chunks, hasher=hasher)
    primary_hdr, meta0 = read_header(reader)
    span0 = data_span(meta0)
    bad = []
    if span0:
        primary_data = reader.read_exact(span0)
        if datasum(primary_hdr) != Reader(iter([primary_data])).copy_summed(span0):
            bad.append("PRIMARY")
        primary = primary_hdr + primary_data
    else:
        primary = primary_hdr
    staged = []                                         # [part, out, name, data match their DATASUM]
    try:
        n = 0
        while not reader.at_end():
            n += 1
            hdr, meta = read_header(reader)
            name, span = meta.get("EXTNAME"), data_span(meta)
            fh = None
            if name and keep(name, hdr):
                out = Path(path_for(name))
                part = out.with_name(out.name + ".part")
                staged.append([part, out, name, None])  # before writing, so a cut stream removes it too
                fh = part.open("wb")
                fh.write(primary)
                fh.write(hdr)
            try:
                summed = reader.copy_summed(span, fh)
            finally:
                if fh is not None:
                    fh.close()
            want = datasum(hdr)
            if want is not None and want != summed:
                bad.append(name or f"HDU{n}")
            if fh is not None:
                staged[-1][3] = None if want is None else want == summed
        got = hasher.hexdigest().lower()
        if got == md5.lower():
            report = None
            save = {e: ok is not False for *_, e, ok in staged}
            if bad:
                report = dict(md5=None, dropped=[e for e, k in save.items() if not k], bad=bad)
        elif salvage_md5 and got == salvage_md5.lower():
            if not bad or "PRIMARY" in bad:
                raise Damaged(f"MD5 {got} is not the record {md5}, and no extension's data can be blamed")
            save = {e: ok is True for *_, e, ok in staged}
            report = dict(md5=got, dropped=[e for e, k in save.items() if not k], bad=bad)
        else:
            raise Mismatch(md5, got)
        kept = []
        for part, out, e, _ in staged:
            if save[e]:
                os.replace(part, out)
                kept.append(e)
            else:
                part.unlink()
        return kept, report
    except BaseException:
        for part, *_ in staged:
            part.unlink(missing_ok=True)
        raise


RETRIES = []        # one entry per retried download (list.append is safe across threads); the run reports them


def retrieve(session, md5, keep, path_for, tries=8):
    """Whole-file stream with retries; returns (kept names, report) as stream_keep does.

    A cut connection is retried (the archive cuts some streams part-way, seen 16 December 2026; requests raises on
    the short read). A wrong MD5 is retried too. If the next try brings the same wrong bytes, the archive's copy is
    what it is, and that try keeps the CCDs whose data match their DATASUM. Three wrong MD5s that never repeat, or
    a copy where no CCD can be blamed, raise Damaged."""
    seen, wrong = None, 0
    for attempt in range(tries):
        try:
            with session.get(f"{API}/retrieve/{md5}/", stream=True, timeout=(30, 300)) as r:
                r.raise_for_status()
                return stream_keep(r.iter_content(1 << 20), md5, keep, path_for, salvage_md5=seen)
        except Damaged:
            raise
        except Mismatch as ex:
            wrong += 1
            if wrong == 3:
                raise Damaged(str(ex)) from ex
            seen = ex.got
        except (ValueError, OSError):
            pass
        RETRIES.append(md5)
        time.sleep(min(120, 15 * (attempt + 1)))
    raise Unreachable(f"gave up on {md5} after {tries} tries")


# per-CCD retrieval --------------------------------------------------------------------------------------------
# On 16-17 December 2026 an f217-01 exposure kept 19 of its 61 CCDs on average, so whole-file streaming sent about
# 3x the bytes kept (4x with the masks' share). The archive's header service lists every CCD's header without pixel
# data, and ?hdus= sends only the listed extensions: byte for byte the same primary header, extension headers and
# data as the whole file (checked on c4d_140423_024848). Each CCD is checked against its own DATASUM; the whole-file
# MD5 no longer applies, since the archive's record is for the whole file.

def headers(session, md5, tries=6):
    """Every HDU header of an archive file as dicts, from the archive's header service (no pixel data)."""
    for attempt in range(tries):
        try:
            r = session.get(f"{API}/header/{md5}/?format=json", stream=False, timeout=(30, 120))
            r.raise_for_status()
            return r.json()
        except (ValueError, OSError):
            RETRIES.append(md5)
            time.sleep(min(120, 15 * (attempt + 1)))
    raise Unreachable(f"no headers for {md5} after {tries} tries")


def header_bytes(h):
    """A header-service dict as FITS header bytes, for keep() (only the WCS and sizes are used)."""
    from astropy.io import fits
    out = fits.Header()
    for k, v in h.items():
        if k and k not in ("COMMENT", "HISTORY") and isinstance(v, (str, int, float, bool)):
            try:
                out[k] = v
            except (ValueError, KeyError):
                pass
    return out.tostring().encode("ascii", errors="replace")


def stream_ccds(chunks, wanted, path_for):
    """Read a ?hdus= response. Each wanted extension is saved as primary header + extension, the stored format,
    only when its data match the DATASUM it carries. Returns (saved names, names failing or lacking DATASUM).
    A cut stream raises ValueError; CCDs completed before the cut stay saved."""
    reader = Reader(chunks)
    primary_hdr, meta0 = read_header(reader)
    span0 = data_span(meta0)
    primary = primary_hdr + (reader.read_exact(span0) if span0 else b"")
    got, bad = [], []
    while not reader.at_end():
        hdr, meta = read_header(reader)
        name, span = meta.get("EXTNAME"), data_span(meta)
        if name not in wanted:
            reader.copy_summed(span)
            continue
        out = Path(path_for(name))
        part = out.with_name(out.name + ".part")
        try:
            with part.open("wb") as fh:
                fh.write(primary)
                fh.write(hdr)
                summed = reader.copy_summed(span, fh)
            if datasum(hdr) is not None and datasum(hdr) == summed:
                os.replace(part, out)
                got.append(name)
            else:
                bad.append(name)
        finally:
            part.unlink(missing_ok=True)
    return got, bad


def retrieve_ccds(session, md5, keep, path_for, tries=8):
    """Only the CCDs keep(name, header bytes) accepts, chosen from the header service and fetched with ?hdus=.
    Returns (saved names, report) like stream_keep. A CCD whose data fail their DATASUM twice is dropped and
    reported; CCDs still missing after tries raise Unreachable."""
    want = {}
    for i, h in enumerate(headers(session, md5)[1:], 1):
        name = h.get("EXTNAME")
        if name and keep(name, header_bytes(h)):
            want[name] = i
    saved, fails = [], defaultdict(int)
    for attempt in range(tries):
        ask = {n: i for n, i in want.items() if n not in saved and fails[n] < 2}
        if not ask:
            break
        complete = False
        try:
            url = f"{API}/retrieve/{md5}/?hdus={','.join(str(i) for i in sorted(ask.values()))}"
            with session.get(url, stream=True, timeout=(30, 300)) as r:
                r.raise_for_status()
                got, bad = stream_ccds(r.iter_content(1 << 20), set(ask), path_for)
            saved += got
            for n in bad:
                fails[n] += 1
            complete = set(ask) <= set(got) | set(bad)
        except (ValueError, OSError):
            pass
        if not complete:
            RETRIES.append(md5)
            time.sleep(min(120, 15 * (attempt + 1)))
    lost = [n for n in want if n not in saved and fails[n] < 2]
    if lost:
        raise Unreachable(f"{md5}: {len(lost)} CCDs not received in {tries} tries")
    dropped = [n for n in want if n not in saved]
    return [n for n in want if n in saved], (dict(md5=None, dropped=dropped, bad=dropped) if dropped else None)


# bundles ------------------------------------------------------------------------------------------------------

def digest(path, algorithm):
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def member_digest(tar, member):
    h, f = hashlib.sha256(), tar.extractfile(member)
    for block in iter(lambda: f.read(1 << 22), b""):
        h.update(block)
    return h.hexdigest()


def bundles(folder: Path, rel_dir: str, out: Path):
    """One tar per CCD of the files in folder, members named rel_dir/<file> (rel_dir starts with data/). Yields
    (Drive path of the tar, local tar, manifest as drive_bundles.build writes it), one CCD at a time, so only one
    tar exists at once if the caller deletes it before asking for the next."""
    groups = defaultdict(list)
    for p in sorted(folder.iterdir()):
        m = NAME.match(p.name)
        if m:
            groups[m.group(1) or "all"].append(p)
    out.mkdir(parents=True, exist_ok=True)
    for ccd, files in sorted(groups.items()):
        tar_path = out / f"{ccd}.tar"
        hashes = {f"{rel_dir}/{p.name}": digest(p, "sha256") for p in files}
        with tarfile.open(tar_path, "w") as tar:
            for p in files:
                tar.add(p, arcname=f"{rel_dir}/{p.name}")
        with tarfile.open(tar_path) as tar:
            seen = {m.name: member_digest(tar, m) for m in tar}
        if seen != hashes:
            raise RuntimeError(f"bundle does not match its files: {tar_path}")
        yield (f"{rel_dir.removeprefix('data/')}/{ccd}.tar", tar_path,
               dict(bytes=tar_path.stat().st_size, md5=digest(tar_path, "md5"), files=hashes))


# Drive (Colab only) -------------------------------------------------------------------------------------------

class Drive:
    """Paths are relative to the single folder tno-search in My Drive, which must already exist.
    The API client is not safe across threads, so run() uploads one bundle at a time through it."""
    PARALLEL = False
    FOLDER = "application/vnd.google-apps.folder"

    def __init__(self, service):
        q = f"name = '{ROOT_FOLDER}' and 'root' in parents and mimeType = '{self.FOLDER}' and trashed = false"
        found = service.files().list(q=q, fields="files(id)").execute()["files"]
        if len(found) != 1:
            raise RuntimeError(f"expected one '{ROOT_FOLDER}' folder in My Drive, found {len(found)}: wrong account?")
        self.s, self.ids, self.sent = service, {"": found[0]["id"]}, 0

    def _find(self, name, parent, folder=False):
        q = f"name = '{name}' and '{parent}' in parents and trashed = false"
        if folder:
            q += f" and mimeType = '{self.FOLDER}'"
        files = self.s.files().list(q=q, fields="files(id,md5Checksum,size)", pageSize=5).execute()["files"]
        if len(files) > 1:
            raise RuntimeError(f"two Drive items named {name} in one folder")
        return files[0] if files else None

    def folder(self, path):
        if path not in self.ids:
            parent, _, name = path.rpartition("/")
            pid = self.folder(parent)
            f = self._find(name, pid, folder=True) or self.s.files().create(
                body=dict(name=name, mimeType=self.FOLDER, parents=[pid]), fields="id").execute()
            self.ids[path] = f["id"]
        return self.ids[path]

    def exists(self, path):
        parent, _, name = path.rpartition("/")
        return self._find(name, self.folder(parent)) is not None

    def put(self, media, path):
        from googleapiclient.errors import HttpError
        parent, _, name = path.rpartition("/")
        pid = self.folder(parent)
        old = self._find(name, pid)
        fields = "id,md5Checksum,size"
        req = (self.s.files().update(fileId=old["id"], media_body=media, fields=fields) if old else
               self.s.files().create(body=dict(name=name, parents=[pid]), media_body=media, fields=fields))
        resp, tries = None, 0
        while resp is None:
            try:
                _, resp = req.next_chunk()
            except HttpError as e:
                if e.resp.status in (429, 500, 502, 503, 504) and tries < 8:
                    tries += 1
                    time.sleep(min(120, 2 ** tries))
                    continue
                raise
        return resp

    def upload(self, local, path):
        from googleapiclient.http import MediaFileUpload
        resp = self.put(MediaFileUpload(str(local), mimetype="application/x-tar", chunksize=64 << 20, resumable=True), path)
        self.sent += int(resp["size"])
        return resp

    def write_json(self, obj, path):
        from googleapiclient.http import MediaIoBaseUpload
        data = json.dumps(obj, indent=1).encode()
        return self.put(MediaIoBaseUpload(io.BytesIO(data), mimetype="application/json", resumable=True), path)


class MountedDrive:
    """The same calls as Drive, through Colab's Drive mount (google.colab.drive.mount, or `colab drivemount`).

    Writes reach Google in the background. The mount shows each file's Drive id and Google's MD5 as the extended
    attributes user.drive.id and user.drive.md5: until the upload is done the id starts with "local-" and the MD5 is
    empty (seen 16 December 2026). So a write returns only once Google reports the expected MD5 under a real id.
    google_md5=False (for tests on a plain folder) reads the MD5 back from the file instead."""

    PARALLEL = True

    def __init__(self, root=f"/content/drive/MyDrive/{ROOT_FOLDER}", google_md5=True, wait_s=7200):
        self.root, self.google_md5, self.wait_s, self.sent = Path(root), google_md5, wait_s, 0
        self._lock = threading.Lock()
        if not self.root.is_dir():
            raise RuntimeError(f"{self.root} not found: is Drive mounted, and is this the right account?")

    def exists(self, path):
        return (self.root / path).is_file()

    def read_json(self, path):
        return json.loads((self.root / path).read_text())

    def _google(self, dest, want):
        def attr(name):
            try:
                return os.getxattr(dest, name).decode(errors="replace")
            except OSError:
                return ""
        t0 = time.time()
        while True:
            got = attr("user.drive.md5") if not attr("user.drive.id").startswith("local") else ""
            if got == want or time.time() - t0 > self.wait_s:
                return got
            time.sleep(2)

    def _write(self, path, copy, want):
        dest = self.root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        copy(part)
        os.replace(part, dest)
        md5 = self._google(dest, want) if self.google_md5 else digest(dest, "md5")
        return {"md5Checksum": md5, "size": str(dest.stat().st_size)}

    def upload(self, local, path):
        resp = self._write(path, lambda part: shutil.copyfile(local, part), digest(local, "md5"))
        with self._lock:
            self.sent += int(resp["size"])
        return resp

    def write_json(self, obj, path):
        data = json.dumps(obj, indent=1).encode()
        resp = self._write(path, lambda part: part.write_bytes(data), hashlib.md5(data).hexdigest())
        if resp["md5Checksum"] != hashlib.md5(data).hexdigest():
            raise RuntimeError(f"Drive did not confirm {path}")
        return resp


# the run ------------------------------------------------------------------------------------------------------

def kept_bytes(folder):
    """Bytes in folder for progress lines. Download threads rename .part files meanwhile, so a file can vanish
    between listing and stat (crashed a 24-worker run on 17 December 2026): such files are skipped."""
    total = 0
    for p in Path(folder).iterdir():
        try:
            total += p.stat().st_size
        except FileNotFoundError:
            pass
    return total


def chunks(plan, names, folders=None):
    """folders: {field: [folder, ...]} to fetch only those chunks, e.g. the season holding a search window."""
    fields = {f["name"]: f for f in plan["fields"]}
    for n in names:
        seen = [c["folder"] for c in fields[n]["chunks"]]
        if len(seen) != len(set(seen)):            # two chunks in one folder would overwrite each other
            raise ValueError(f"{n}: chunk folders repeat: {sorted({x for x in seen if seen.count(x) > 1})}")
    for n in names:
        f = fields[n]
        for c in f["chunks"]:
            if folders is not None and c["folder"] not in folders.get(n, ()):
                continue
            yield f, c, f"data/planet_x2/fields/{f['name']}/raw/{c['folder']}"


def summary(plan, names):
    rows = [(f["name"], c["folder"], len(c["keys"]), c["est_gb"]) for f, c, _ in chunks(plan, names)]
    print(f"{len(names)} fields, {len(rows)} chunks, {sum(r[2] for r in rows)} exposures, ~{sum(r[3] for r in rows):.0f} GB")
    for r in rows:
        print("  %-8s %-10s %4d exposures  ~%5.1f GB" % r)


def repair_plan(plan, names, drive):
    """A plan that refetches the exposures that earlier runs listed as damaged (under the DATASUM rule of
    stream_keep) or unreachable (the archive often serves them on a later night). Fields with a chunk not yet done are left out.

    Each repaired chunk gets a new folder <season>_<j>, numbered after the plan's own chunks of that season in plan
    order, so the bundles already on Drive stay as they are, and a repair that was cut off is redone in the same
    folder. A chunk whose repair is done is left out. Needs drive.read_json (MountedDrive)."""
    fields = []
    for f in plan["fields"]:
        if f["name"] not in names:
            continue
        raw = f"{MANIFESTS}/planet_x2/fields/{f['name']}/raw"
        if not all(drive.exists(f"{raw}/{c['folder']}/_done.json") for c in f["chunks"]):
            continue
        last = defaultdict(int)
        for c in f["chunks"]:
            season, j = c["folder"].rsplit("_", 1)
            last[season] = max(last[season], int(j))
        chunks = []
        for c in f["chunks"]:
            done = drive.read_json(f"{raw}/{c['folder']}/_done.json")
            redo = sorted(set(done["damaged"]) | set(done.get("unreachable", [])))
            if not redo:
                continue
            season = c["folder"].rsplit("_", 1)[0]
            last[season] += 1
            folder = f"{season}_{last[season]}"
            if drive.exists(f"{raw}/{folder}/_done.json"):
                continue
            chunks.append(dict(folder=folder, keys=redo, repairs=c["folder"],
                               est_gb=c["est_gb"] * len(redo) / len(c["keys"])))
        if chunks:
            fields.append(dict(f, chunks=chunks))
    return dict(plan, fields=fields)


def run(plan, names, drive, session, work="/content/work", max_gb=60, daily_gb=700, workers=4, uploads=1,
        min_free_gb=15, folders=None, per_ccd=True, whole_sep=None):
    """Fetch the chunks of the named fields until done or until max_gb (this run) would be passed.
    session is used for archive queries; each download thread opens its own. workers downloads run at once;
    uploads bundles go to Drive at once when the Drive allows it (MountedDrive), else one at a time.
    folders limits the run to some chunks (see chunks). per_ccd fetches only the kept CCDs (retrieve_ccds);
    per_ccd=False streams whole files and checks their MD5 (retrieve). With per_ccd and whole_sep set (e.g.
    WHOLE_SEP), an image centred within whole_sep deg of the field and every mask come whole instead; on
    21 December 2026 that was no faster than per CCD head to head (docs/data.md), so the default is per CCD.

    Pipelined: while one chunk is bundled and uploaded in the background, the next chunk downloads. At most one
    chunk waits for upload, so the disk holds at most two chunks. An upload failure stops the run before the next
    chunk starts; a download failure waits for the upload in flight, so no half-written manifest is left behind."""
    import requests
    local_session = threading.local()

    def thread_session():
        if not hasattr(local_session, "s"):
            local_session.s = requests.Session()
        return local_session.s

    work = Path(work)
    found = {}
    start = time.time()

    def fetch_for(record, f):
        """retrieve (whole file, MD5) or retrieve_ccds (?hdus=) for one archive record of field f."""
        if not per_ccd:
            return retrieve
        if whole_sep is None:
            return retrieve_ccds
        ra, dec = record.get("ra_center"), record.get("dec_center")
        if "_ood_" in record["archive_filename"]:
            return retrieve
        if ra is not None and dec is not None and separation(ra, dec, f["ra"], f["dec"]) <= whole_sep:
            return retrieve
        return retrieve_ccds
    n_up = uploads if getattr(drive, "PARALLEL", False) else 1
    finisher = cf.ThreadPoolExecutor(1)       # bundles and uploads one chunk while the next downloads
    pending = None                            # (future, est bytes) of the chunk being uploaded

    def wait_pending():
        nonlocal pending
        if pending is not None:
            fut, pending = pending[0], None
            fut.result()

    def finish(f, c, rel_dir, man_dir, local, ccds, damaged, unreachable, partial, gone, nomask, retries):
        t1 = time.time()

        def put(path, tar_path, man):
            resp = drive.upload(tar_path, path)
            if resp.get("md5Checksum") != man["md5"] or int(resp["size"]) != man["bytes"]:
                raise RuntimeError(f"Drive copy differs from the bundle: {path}")
            drive.write_json(man, f"{MANIFESTS}/{path}.json")
            tar_path.unlink()
            return path, man["bytes"]

        tars, inflight = {}, set()
        up = cf.ThreadPoolExecutor(n_up)
        try:
            for item in bundles(local, rel_dir, work / "tars" / rel_dir):
                inflight.add(up.submit(put, *item))
                if len(inflight) >= n_up:                      # at most this many tars on local disk
                    done, inflight = cf.wait(inflight, return_when=cf.FIRST_COMPLETED)
                    tars.update(d.result() for d in done)
            tars.update(d.result() for d in cf.as_completed(inflight))
        except BaseException:
            up.shutdown(wait=True, cancel_futures=True)        # a half-written manifest must not be left behind
            raise
        up.shutdown()
        drive.write_json(dict(field=f["name"], folder=c["folder"], repairs=c.get("repairs"),
                              exposures=sorted(k for k, v in ccds.items() if v),
                              no_ccd_in_field=sorted(k for k, v in ccds.items()
                                                     if not v and k not in damaged + unreachable and k not in partial),
                              gone=gone, no_mask=nomask, damaged=damaged, unreachable=unreachable,
                              checksum_drops=partial, retries=retries, bundles=sorted(tars),
                              bytes=sum(tars.values()), finished=time.strftime("%Y-%m-%d %H:%M:%S")),
                         f"{man_dir}/_done.json")
        shutil.rmtree(local)
        print(f"{f['name']} {c['folder']}: {len(tars)} bundles, {sum(tars.values()) / 1e9:.1f} GB "
              f"on Drive in {(time.time() - t1) / 60:.0f} min; {len(damaged)} damaged, {len(partial)} with CCDs dropped "
              f"by DATASUM, {len(unreachable)} unreachable, "
              f"{retries} retried downloads, {len(gone)} gone, {len(nomask)} without mask. "
              f"Run total {drive.sent / 1e9:.1f} GB in {(time.time() - start) / 3600:.1f} h", flush=True)

    stopped = False
    try:
        for f, c, rel_dir in chunks(plan, names, folders):
            man_dir = f"{MANIFESTS}/{rel_dir.removeprefix('data/')}"
            if drive.exists(f"{man_dir}/_done.json"):
                print(f"{f['name']} {c['folder']}: already on Drive")
                continue
            if pending is not None and pending[0].done():
                wait_pending()                                 # surface an upload failure before more downloads
            queued = pending[1] if pending is not None else 0
            if (drive.sent + queued + c["est_gb"] * 1e9) / 1e9 > min(max_gb, daily_gb):
                print(f"stopping: the next chunk (~{c['est_gb']:.0f} GB) would pass this run's limit")
                stopped = True
                break
            if f["name"] not in found:
                half = f["keep_deg"] + 1.2
                found[f["name"]] = [find(session, p, f["ra"], f["dec"], half) for p in ("image", "dqmask")]
            pairs, gone, nomask = choose(*found[f["name"]], c["keys"])
            local = work / rel_dir
            shutil.rmtree(local, ignore_errors=True)
            local.mkdir(parents=True)
            keep = near(f["ra"], f["dec"], f["keep_deg"])
            damaged, unreachable, partial, ccds = [], [], {}, {}

            def one(item, local=local, keep=keep, f=f):
                """Returns (key, CCDs saved with both image and mask, checksum reports or None, error or None)."""
                key, (img, dqm) = item
                if shutil.disk_usage(work).free < min_free_gb * 1e9:
                    raise RuntimeError("Colab disk is nearly full")
                try:
                    reports = {}
                    names_, reports["img"] = fetch_for(img, f)(thread_session(), img["md5sum"], keep,
                                                      lambda e: local / f"{key}_{e}_img.fits")
                    if names_:
                        masked, reports["dqm"] = fetch_for(dqm, f)(thread_session(), dqm["md5sum"],
                                                          lambda e, h, s=set(names_): e in s,
                                                          lambda e: local / f"{key}_{e}_dqm.fits")
                        for e in set(names_) - set(masked):       # a CCD is kept only with its mask
                            (local / f"{key}_{e}_img.fits").unlink()
                        names_ = [e for e in names_ if e in set(masked)]
                    return key, names_, {k: v for k, v in reports.items() if v} or None, None
                except (Damaged, Unreachable) as bad:
                    for p in local.glob(f"{key}_*"):
                        p.unlink()
                    return key, [], None, bad

            t0, r0 = time.time(), len(RETRIES)
            ex = cf.ThreadPoolExecutor(workers)
            try:
                for n, (key, names_, report, err) in enumerate(ex.map(one, sorted(pairs.items())), 1):
                    ccds[key] = names_
                    if report:
                        partial[key] = report
                    if err:
                        (damaged if isinstance(err, Damaged) else unreachable).append(key)
                    if n % 20 == 0 or n == len(pairs):
                        gb = kept_bytes(local) / 1e9
                        print(f"  {f['name']} {c['folder']}: {n}/{len(pairs)} exposures, {gb:.1f} GB kept, "
                              f"{(time.time() - t0) / 60:.0f} min", flush=True)
            except BaseException:
                ex.shutdown(wait=False, cancel_futures=True)  # stop at the first failure, not after every download
                raise
            ex.shutdown()
            retries = len(RETRIES) - r0
            wait_pending()                                     # at most one chunk waits for upload
            pending = (finisher.submit(finish, f, c, rel_dir, man_dir, local, ccds, damaged, unreachable, partial,
                                       gone, nomask, retries), c["est_gb"] * 1e9)
        wait_pending()
    finally:
        if pending is not None:
            cf.wait([pending[0]])                              # let the upload in flight finish its manifests
        finisher.shutdown(wait=True)
    if not stopped:
        print("all requested chunks are on Drive")
