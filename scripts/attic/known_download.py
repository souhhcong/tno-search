"""Known-TNO benchmark, step 2: fetch the extra DECam CCD HDUs (image + DQ mask) needed to build
difference stamps around every known object (data/known_bench/hits.ecsv).

For each object-night, a box of +-BOX_HALF arcsec around the object's mean position is needed in
every usable exposure (FWHM <= TARGET_FWHM), so that the template can be built from other nights.
usage: python -I scripts/known_download.py [--dry-run]
"""
import concurrent.futures as cf
import json
import os
import sys
import time
import urllib.request

import numpy as np
from astropy.table import Table

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from known_query import ccd_wcs  # noqa: E402
from s2_common import RAW, TARGET_FWHM  # noqa: E402

API = "https://astroarchive.noirlab.edu/api"
OUT = "data/known_bench"
BOX_HALF = 110.0  # arcsec
DRY = "--dry-run" in sys.argv


def usable(hdrs):
    fw = [h.get("FWHM") for h in hdrs[1:] if h.get("FWHM")]
    return bool(fw) and np.median(fw) * 0.263 <= TARGET_FWHM


def main():
    plan = json.load(open(f"{RAW}/plan.json"))
    hits = Table.read(f"{OUT}/hits.ecsv")
    night = np.floor(np.asarray(hits["mjd"]) - 0.625).astype(int)
    centres = []
    for name in sorted(set(hits["name"])):
        for n in sorted(set(night[hits["name"] == name])):
            s = (hits["name"] == name) & (night == n)
            centres.append((float(np.mean(hits["ra"][s])), float(np.mean(hits["dec"][s]))))
    print(len(centres), "object-nights")

    jobs, exps = [], []
    for key, im, mk, _ in plan:
        hdrs = json.load(open(f"{RAW}/{key}_hdr.json"))
        if not usable(hdrs) or mk is None:
            continue
        exps.append(key)
        for i, h in enumerate(hdrs[1:], start=1):
            w, nx, ny = ccd_wcs(h)
            ra, dec = w.all_pix2world([0, nx, 0, nx], [0, 0, ny, ny], 0)
            for cra, cdec in centres:
                ee = (ra - cra) * np.cos(np.radians(cdec)) * 3600
                nn = (dec - cdec) * 3600
                if ee.max() > -BOX_HALF and ee.min() < BOX_HALF and nn.max() > -BOX_HALF and nn.min() < BOX_HALF:
                    ext = h["EXTNAME"]
                    for kind, rec in (("img", im), ("dqm", mk)):
                        out = os.path.join(RAW, f"{key}_{ext}_{kind}.fits")
                        if not os.path.exists(out):
                            jobs.append((f"{API}/retrieve/{rec['md5sum']}/?hdus={i}", out))
                    break
    jobs = sorted(set(jobs))
    print(f"{len(exps)} usable exposures; {len(jobs)} files to fetch (~{len(jobs) / 2 * 5.4 / 1024:.1f} GB)")
    if DRY:
        return

    def fetch(job):
        url, out = job
        for attempt in range(5):
            try:
                urllib.request.urlretrieve(url, out + ".part")
                os.rename(out + ".part", out)
                return
            except Exception as ex:
                print("retry", os.path.basename(out), ex, flush=True)
                time.sleep(10 * (attempt + 1))
        raise RuntimeError(out)

    with cf.ThreadPoolExecutor(8) as ex:
        for k, _ in enumerate(ex.map(fetch, jobs), 1):
            if k % 50 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
