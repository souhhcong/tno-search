"""Download the DECam instcal CCDs (image + data-quality mask) needed for the S2 search.

Only CCDs overlapping the search box swept along all trajectories (D_MIN..D_MAX,
+-orbital drift) on that night are fetched. Usage: s2_download.py [--dry-run]
"""
import concurrent.futures as cf
import json
import os
import sys
import time
import urllib.request

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from s2_common import (BOX_ARCMIN, D_MAX, D_MIN, FIELD_DEC, FIELD_RA, MJD_HI, MJD_LO, RAW,
                       V_ORB_MAX, offsets)

API = "https://astroarchive.noirlab.edu/api"
DRY = "--dry-run" in sys.argv
WORKERS = 8
os.makedirs(RAW, exist_ok=True)


def post(url, payload):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))


def find(prod):
    r = post(f"{API}/adv_search/find/?limit=1000", {
        "outfields": ["md5sum", "archive_filename", "ifilter", "exposure", "dateobs_center",
                      "ra_center", "dec_center", "filesize"],
        "search": [["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", prod],
                   ["ra_center", FIELD_RA - 0.05, FIELD_RA + 0.05], ["dec_center", FIELD_DEC - 0.05, FIELD_DEC + 0.05],
                   ["caldat", Time(MJD_LO, format="mjd").iso[:10], Time(MJD_HI, format="mjd").iso[:10]],
                   ["exposure", 89, 1000]]})
    for x in r[1:]:
        x["mjd_obs"] = Time(x["dateobs_center"].rstrip("Z")).mjd
    return [x for x in r[1:] if MJD_LO <= x["mjd_obs"] <= MJD_HI]


imgs = find("image")
masks = {os.path.basename(m["archive_filename"]).replace("_ood_", "_X_"): m for m in find("dqmask")}
print(len(imgs), "images,", len(masks), "masks")

# keep only latest processing version per exposure
by_exp = {}
for im in imgs:
    key = os.path.basename(im["archive_filename"]).split("_ooi_")[0]
    if key not in by_exp or im["archive_filename"] > by_exp[key]["archive_filename"]:
        by_exp[key] = im

def get_header(item):
    key, im = item
    hf = os.path.join(RAW, f"{key}_hdr.json")
    if not os.path.exists(hf):
        urllib.request.urlretrieve(f"{API}/header/{im['md5sum']}/?format=json", hf + ".part")
        os.rename(hf + ".part", hf)


with cf.ThreadPoolExecutor(WORKERS) as ex:
    list(ex.map(get_header, sorted(by_exp.items())))
print("headers ready", flush=True)

ref = 0.5 * (MJD_LO + MJD_HI)
half = BOX_ARCMIN * 30 + 30  # half box + 30" margin, arcsec
plan = []
total = 0
for key, im in sorted(by_exp.items()):
    mjd = im["mjd_obs"]
    o = offsets([mjd], ref, 1 / D_MIN)[0], offsets([mjd], ref, 1 / D_MAX)[0]
    drift = V_ORB_MAX * abs(mjd - ref)
    e_lo = min(o[0][0], o[1][0]) - half - drift
    e_hi = max(o[0][0], o[1][0]) + half + drift
    n_lo = min(o[0][1], o[1][1]) - half - drift
    n_hi = max(o[0][1], o[1][1]) + half + drift
    hf = os.path.join(RAW, f"{key}_hdr.json")
    hdrs = json.load(open(hf))
    want = []
    for i, h in enumerate(hdrs[1:], start=1):
        hdr = fits.Header()
        for k, v in h.items():
            if k in ("COMMENT", "HISTORY", "") or isinstance(v, (list, dict)):
                continue
            try:
                hdr[k] = v
            except Exception:
                pass
        hdr["NAXIS"] = 2
        w = WCS(hdr)
        nx, ny = h["NAXIS1"], h["NAXIS2"]
        ra, dec = w.all_pix2world([0, nx, 0, nx, nx / 2], [0, 0, ny, ny, ny / 2], 0)
        ee = (ra - FIELD_RA) * np.cos(np.radians(FIELD_DEC)) * 3600
        nn = (dec - FIELD_DEC) * 3600
        if ee.max() > e_lo and ee.min() < e_hi and nn.max() > n_lo and nn.min() < n_hi:
            want.append((i, h.get("EXTNAME")))
    mkey = os.path.basename(im["archive_filename"]).replace("_ooi_", "_X_")
    mk = masks.get(mkey)
    plan.append((key, im, mk, want))
    total += len(want)
    print(f"{key} {im['ifilter'][0]} mjd={mjd:.3f} CCDs={[w[1] for w in want]} mask={'yes' if mk else 'NO'}")

print(f"{len(plan)} exposures, {total} CCD HDUs, ~{total * 5.6 / 1024:.2f} GB incl. masks")
if DRY:
    sys.exit()

def fetch(url, out):
    for attempt in range(5):
        try:
            urllib.request.urlretrieve(url, out + ".part")
            os.rename(out + ".part", out)
            return out
        except Exception as ex:
            print("retry", os.path.basename(out), ex, flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"failed to download {out}")


# The archive cuts each HDU out of a ~318 MB file per request, so requests are
# latency-bound; run them concurrently.
jobs = []
for key, im, mk, want in plan:
    for i, ext in want:
        for kind, rec in (("img", im), ("dqm", mk)):
            out = os.path.join(RAW, f"{key}_{ext}_{kind}.fits")
            if rec is not None and not os.path.exists(out):
                jobs.append((f"{API}/retrieve/{rec['md5sum']}/?hdus={i}", out))
print(f"{len(jobs)} files to fetch with {WORKERS} parallel requests", flush=True)
with cf.ThreadPoolExecutor(WORKERS) as ex:
    for n, _ in enumerate(ex.map(lambda j: fetch(*j), jobs), 1):
        if n % 20 == 0 or n == len(jobs):
            print(f"{n}/{len(jobs)} files", flush=True)
json.dump([(k, im, mk, w) for k, im, mk, w in plan], open(os.path.join(RAW, "plan.json"), "w"))
print("all downloads complete")
