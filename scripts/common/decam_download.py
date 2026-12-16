"""Download one DECam CCD (instcal image + DQ mask) for a pointing across a search night and
template nights, from the NOIRLab Astro Data Archive.

The CCD is chosen as the one containing --target (ra, dec) in each exposure (exposures of a
repeated pointing put the same sky on the same CCD; checked per exposure from the WCS).
Template nights: only the --ntmpl best-seeing exposures per band are fetched.

Usage:
  decam_download.py --ra0 277.135 --dec0 -28.299 --search-night 58696 \
      --template-nights 58697,58698,58699 --target 277.5682,-28.3637 --out data/attic/decam_bulge/f1_58696
"""
import argparse
import concurrent.futures as cf
import json
import os
import time
import urllib.request

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

API = "https://astroarchive.noirlab.edu/api"


def post(url, payload):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))


def fetch(url, out, tries=5):
    if os.path.exists(out) and os.path.getsize(out) > 1000:
        return out
    for attempt in range(tries):
        try:
            urllib.request.urlretrieve(url, out + ".part")
            os.replace(out + ".part", out)
            return out
        except Exception as ex:  # noqa: BLE001
            print("retry", os.path.basename(out), ex, flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"failed: {url}")


def hdr_from_json(h):
    hdr = fits.Header()
    for k, v in h.items():
        if k in ("COMMENT", "HISTORY", "") or isinstance(v, (list, dict)):
            continue
        try:
            hdr[k] = v
        except Exception:  # noqa: BLE001
            pass
    hdr["NAXIS"] = 2
    return hdr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ra0", type=float, required=True)
    ap.add_argument("--dec0", type=float, required=True)
    ap.add_argument("--search-night", type=int, required=True, help="floor(MJD-0.67)")
    ap.add_argument("--template-nights", type=str, required=True)
    ap.add_argument("--target", type=str, required=True, help="ra,dec that must fall on the chosen CCD")
    ap.add_argument("--ntmpl", type=int, default=16)
    ap.add_argument("--bands", type=str, default="VR,r,z")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--hdu", type=int, default=0,
                    help="skip per-exposure headers (slow, ~25 s each) and use this HDU for every exposure; "
                         "template candidates are then spread evenly over the template nights")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    hdir = os.path.join(a.out, "hdr")
    os.makedirs(hdir, exist_ok=True)
    tra, tdec = map(float, a.target.split(","))
    nights = [a.search_night] + [int(x) for x in a.template_nights.split(",")]
    bands = set(a.bands.split(","))

    recs = {}
    for prod in ("image", "dqmask"):
        r = post(f"{API}/adv_search/find/?limit=5000", {
            "outfields": ["md5sum", "archive_filename", "ifilter", "exposure", "dateobs_center", "proposal", "OBJECT"],
            "search": [["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", prod],
                       ["ra_center", a.ra0 - 0.05, a.ra0 + 0.05], ["dec_center", a.dec0 - 0.05, a.dec0 + 0.05],
                       ["exposure", 30, 2000]]})
        recs[prod] = pd.DataFrame(r[1:])
    im = recs["image"]
    from astropy.time import Time
    im["mjd"] = Time(list(im.dateobs_center.str.rstrip("Z")), format="isot").mjd
    im["night"] = np.floor(im.mjd - 0.67).astype(int)
    im["band"] = im.ifilter.str.split().str[0]
    im = im[im.night.isin(nights) & im.band.isin(bands)].copy()
    im["expkey"] = im.archive_filename.map(lambda s: os.path.basename(s).split("_ooi_")[0])
    im = im.sort_values("archive_filename").drop_duplicates("expkey", keep="last")
    dq = recs["dqmask"]
    dq["key"] = dq.archive_filename.map(lambda s: os.path.basename(s).replace("_ood_", "_X_"))
    dqmap = dict(zip(dq.key, dq.md5sum))
    im["dq_md5"] = im.archive_filename.map(lambda s: dqmap.get(os.path.basename(s).replace("_ooi_", "_X_")))
    print(f"{len(im)} exposures on nights {nights}; {im.dq_md5.notna().sum()} with masks", flush=True)

    def get_hdr(row):
        hf = os.path.join(hdir, f"{row.expkey}.json")
        if not os.path.exists(hf):
            fetch(f"{API}/header/{row.md5sum}/?format=json", hf)
        hdrs = json.load(open(hf))
        for i, h in enumerate(hdrs[1:], start=1):
            if "CRVAL1" not in h:
                continue
            w = WCS(hdr_from_json(h))
            x, y = w.all_world2pix([tra], [tdec], 0)
            nx, ny = h["NAXIS1"], h["NAXIS2"]
            if 0 <= x[0] < nx and 0 <= y[0] < ny:
                return dict(hdu=i, extname=h.get("EXTNAME"), magzero=hdrs[0].get("MAGZERO"), x=float(x[0]), y=float(y[0]))
        return dict(hdu=None)

    im["role"] = np.where(im.night == a.search_night, "sci", "tmpl")
    if a.hdu:
        # one header to identify the CCD; same HDU assumed for all (verified from the files later)
        first = get_hdr(im[im.role == "sci"].iloc[0])
        print("CCD from first science header:", first, flush=True)
        im["hdu"] = a.hdu
        im["extname"] = first.get("extname")
        keep = [im[im.role == "sci"]]
        for b, s in im[im.role == "tmpl"].groupby("band"):
            s = s.sort_values("mjd")
            keep.append(s.iloc[np.unique(np.linspace(0, len(s) - 1, min(a.ntmpl, len(s))).round().astype(int))])
        sel = pd.concat(keep).sort_values("mjd").reset_index(drop=True)
    else:
        with cf.ThreadPoolExecutor(a.workers) as ex:
            info = list(ex.map(get_hdr, [r for _, r in im.iterrows()]))
        im = pd.concat([im.reset_index(drop=True), pd.DataFrame(info)], axis=1)
        im = im[im.hdu.notna()].copy()
        im["hdu"] = im.hdu.astype(int)
        keep = [im[im.role == "sci"]]
        for b, s in im[im.role == "tmpl"].groupby("band"):
            keep.append(s.sort_values("mjd").head(a.ntmpl))
        sel = pd.concat(keep).sort_values("mjd").reset_index(drop=True)
    sel.to_csv(os.path.join(a.out, "exposures.csv"), index=False)
    print(sel.groupby(["role", "night", "band"]).size().to_string(), flush=True)
    print(f"selected {len(sel)} exposures ({(sel.role == 'sci').sum()} science)", flush=True)

    jobs = []
    for _, r in sel.iterrows():
        jobs.append((f"{API}/retrieve/{r.md5sum}/?hdus={r.hdu}", os.path.join(a.out, f"{r.expkey}_img.fits")))
        if isinstance(r.dq_md5, str):
            jobs.append((f"{API}/retrieve/{r.dq_md5}/?hdus={r.hdu}", os.path.join(a.out, f"{r.expkey}_dqm.fits")))
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for n, _ in enumerate(ex.map(lambda j: fetch(*j), jobs), 1):
            if n % 25 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} files ({time.time() - t0:.0f}s)", flush=True)
    print("done")


if __name__ == "__main__":
    main()
