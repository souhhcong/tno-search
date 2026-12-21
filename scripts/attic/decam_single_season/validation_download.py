"""Batch-download matched DECam image and mask extensions. Preserve the original compressed bytes."""
import concurrent.futures as cf
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import requests
from astropy.io import fits
from astropy.table import Table
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from known_query import ccd_wcs
from validation_data import API, ROOT, RAW


def jobs():
    hits = Table.read(ROOT/"hits.ecsv")
    from known_score import MIN_NIGHTS
    nights = np.floor(hits["mjd"]-.625)
    eligible = [name for name in set(hits["name"]) if len(set(nights[hits["name"] == name])) >= MIN_NIGHTS]
    hits = hits[np.isin(hits["name"], eligible)]
    ra, dec = np.asarray(hits["ra"]), np.asarray(hits["dec"])
    for key, im, mask, _ in json.loads((RAW/"plan.json").read_text()):
        headers = json.loads((RAW/f"{key}_hdr.json").read_text())
        want = {}
        for i, h in enumerate(headers[1:], 1):
            w, nx, ny = ccd_wcs(h)
            x, y = w.all_pix2world([0, nx, 0, nx], [0, 0, ny, ny], 0)
            pad = 112/3600
            if ((ra > x.min()-pad) & (ra < x.max()+pad) &
                    (dec > y.min()-pad) & (dec < y.max()+pad)).any():
                want[i] = h["EXTNAME"]
        for kind, rec in (("img", im), ("dqm", mask)):
            missing = {i: name for i, name in want.items() if not (RAW/f"{key}_{name}_{kind}.fits").exists()}
            if missing:
                yield key, kind, rec["md5sum"], missing


def split_hdus(path, key, kind, want):
    with fits.open(path, disable_image_compression=True) as hdus, open(path, "rb") as stream:
        if {h.name for h in hdus[1:]} != set(want.values()):
            raise ValueError(f"unexpected extensions for {key}")
        primary = stream.read(hdus.fileinfo(1)["hdrLoc"])
        for i, h in enumerate(hdus[1:], 1):
            info = hdus.fileinfo(i)
            stream.seek(info["hdrLoc"])
            length = info["datLoc"]+info["datSpan"]-info["hdrLoc"]
            data = stream.read(length)
            if len(data) != length:
                raise ValueError(f"truncated {key}")
            out = RAW/f"{key}_{h.name}_{kind}.fits"
            temp = out.with_suffix(".part")
            temp.write_bytes(primary+data)
            temp.replace(out)


def retrieve(job):
    key, kind, checksum, want = job
    url = f"{API}/retrieve/{checksum}/?hdus=" + ",".join(map(str, want))
    for attempt in range(4):
        try:
            with tempfile.NamedTemporaryFile(dir=RAW) as tmp:
                with requests.get(url, stream=True, timeout=240) as response:
                    response.raise_for_status()
                    for block in response.iter_content(1024*1024):
                        tmp.write(block)
                tmp.flush()
                split_hdus(tmp.name, key, kind, want)
                print(key, kind, len(want), tmp.tell(), flush=True)
            return
        except (OSError, ValueError) as ex:
            print(key, kind, ex, flush=True)
            if attempt == 3:
                raise
            time.sleep(5*(attempt+1))


if __name__ == "__main__":
    tasks = list(jobs())
    print(len(tasks), "requests", sum(len(j[3]) for j in tasks), "extensions", flush=True)
    if "--dry-run" not in sys.argv:
        with cf.ThreadPoolExecutor(6) as pool:
            list(pool.map(retrieve, tasks))
