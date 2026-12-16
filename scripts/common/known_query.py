"""Known-TNO benchmark, step 1: which catalogued distant objects (KBO/Centaur) fall on which
DECam CCD in each S2 exposure.

For every exposure in data/common/s2_raw/plan.json, a SkyBoT cone search (CTIO, code 807) at mid-exposure
lists known objects within 1.15 deg of the pointing; KBOs and Centaurs are kept and placed on a CCD
with that CCD's own WCS (from the archive header JSON). Output: data/decam_single_season/known_bench/hits.ecsv (one row
per object x exposure on silicon) and a download plan of the extra CCDs the benchmark needs.
usage: python -I scripts/common/known_query.py [--mag-max 24.5]
"""
import concurrent.futures as cf
import io
import json
import os
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from s2_common import RAW  # noqa: E402

OUT = "data/decam_single_season/known_bench"
MAGMAX = float(sys.argv[sys.argv.index("--mag-max") + 1]) if "--mag-max" in sys.argv else 24.5
os.makedirs(f"{OUT}/skybot", exist_ok=True)
SKYBOT = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"


def skybot(key, mjd, ra, dec):
    cache = f"{OUT}/skybot/{key}.txt"
    if not os.path.exists(cache):
        q = {"-ep": f"{mjd + 2400000.5:.6f}", "-ra": f"{ra:.5f}", "-dec": f"{dec:.5f}", "-rd": "1.15",
             "-mime": "text", "-output": "all", "-loc": "807", "-filter": "0", "-objFilter": "111"}
        for attempt in range(5):
            try:
                txt = urllib.request.urlopen(f"{SKYBOT}?{urllib.parse.urlencode(q)}", timeout=180).read().decode()
                break
            except Exception as ex:
                print("retry", key, ex, flush=True)
                time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError(key)
        open(cache, "w").write(txt)
    rows = []
    for line in open(cache):
        if line.startswith("#") or "|" not in line:
            continue
        f = [s.strip() for s in line.split("|")]
        cls = f[4]
        if not (cls.startswith("KBO") or cls.startswith("Centaur")):
            continue
        ra_h = [float(v) for v in f[2].split()]
        de = f[3].split()
        sgn = -1 if de[0].startswith("-") else 1
        rows.append(dict(name=f[1], num=f[0], cls=cls, mv=float(f[5]), err=float(f[6]),
                         ra=15 * (ra_h[0] + ra_h[1] / 60 + ra_h[2] / 3600),
                         dec=sgn * (abs(float(de[0])) + float(de[1]) / 60 + float(de[2]) / 3600),
                         dra=float(f[8]), ddec=float(f[9]), dg=float(f[10])))
    return rows


def ccd_wcs(h):
    hdr = fits.Header()
    for k, v in h.items():
        if k in ("COMMENT", "HISTORY", "") or isinstance(v, (list, dict)):
            continue
        try:
            hdr[k] = v
        except Exception:
            pass
    hdr["NAXIS"] = 2
    return WCS(hdr), h["NAXIS1"], h["NAXIS2"]


def main():
    plan = json.load(open(f"{RAW}/plan.json"))
    jobs = []
    for key, im, mk, want in plan:
        hdrs = json.load(open(f"{RAW}/{key}_hdr.json"))
        mjd = float(hdrs[0]["MJD-OBS"]) + 0.5 * float(hdrs[0]["EXPTIME"]) / 86400
        jobs.append((key, im, mjd, hdrs))
    with cf.ThreadPoolExecutor(6) as ex:
        res = list(ex.map(lambda j: skybot(j[0], j[2], j[1]["ra_center"], j[1]["dec_center"]), jobs))

    hits = []
    for (key, im, mjd, hdrs), objs in zip(jobs, res):
        wcss = [(i, h.get("EXTNAME"), *ccd_wcs(h)) for i, h in enumerate(hdrs[1:], start=1)]
        for o in objs:
            for i, ext, w, nx, ny in wcss:
                x, y = w.all_world2pix([[o["ra"], o["dec"]]], 0)[0]
                if 15 <= x < nx - 15 and 15 <= y < ny - 15:   # keep a PSF-sized margin from the edge
                    hits.append(dict(o, key=key, band=im["ifilter"][0], mjd=mjd, hdu=i, ccd=ext,
                                     x=float(x), y=float(y)))
                    break
    t = Table(hits)
    t.write(f"{OUT}/hits.ecsv", overwrite=True)
    names = sorted(set(t["name"]))
    print(f"{len(names)} known KBOs/Centaurs on silicon in {len(set(t['key']))} exposures, {len(t)} object-exposures")
    for n in sorted(names, key=lambda n: float(np.min(t["mv"][t["name"] == n]))):
        s = t[t["name"] == n]
        nights = sorted(set(int(np.floor(m - 0.625)) for m in s["mjd"]))
        print(f"  {n:12s} {s['cls'][0]:24s} V={np.min(s['mv']):4.1f} d={s['dg'][0]:5.1f} AU  "
              f"{len(s):2d} exps / {len(nights):2d} nights  posErr {np.max(s['err']):6.2f}\"  CCDs {sorted(set(s['ccd']))}")

    # extra CCDs needed: every CCD a bright-enough object touches, in every exposure (for templates)
    sel = t[t["mv"] <= MAGMAX]
    need = sorted(set(sel["ccd"]))
    have = {(k, e) for k, _, _, w in plan for _, e in w}
    dl = []
    for key, im, mjd, hdrs in jobs:
        for i, h in enumerate(hdrs[1:], start=1):
            if h.get("EXTNAME") in need and (key, h.get("EXTNAME")) not in have:
                dl.append((key, i, h.get("EXTNAME")))
    json.dump(dict(mag_max=MAGMAX, ccds=need, downloads=dl), open(f"{OUT}/download_plan.json", "w"), indent=0)
    print(f"V<={MAGMAX}: {len(set(sel['name']))} objects on CCDs {need}; "
          f"{len(dl)} extra CCD HDUs to fetch (~{len(dl) * 5.4 / 1024:.1f} GB incl. masks)")


if __name__ == "__main__":
    main()
