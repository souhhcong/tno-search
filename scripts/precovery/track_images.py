"""Find and download the public DECam chips that an orbit family crossed. --target j0250 or j0301 picks a body seen once.

    track_images.py plan    archive query, headers and chip list -> plan.json, no pixels
    track_images.py fetch   the chips and masks in plan.json, needs an approved byte limit (--max-gb)
"""

import argparse
import concurrent.futures as cf
import json
import re
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import requests
from astropy.io import fits
from astropy.wcs import WCS
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
import cross_archive
import one_point
import two_point_orbits as orbits
from archive_pool import ArchivePool

DATA = Path("data/precovery")
API = "https://astroarchive.noirlab.edu/api"
FIELDS = ["md5sum", "archive_filename", "dateobs_center", "ifilter", "exposure", "filesize",
          "ra_center", "dec_center", "proposal", "release_date"]
COPIES = ("v1", "vx", "d1", "ls9", "ls10", "ls11")  # the ls copies have no MAGZERO
TRACK_ORBITS = 3000
FIELD_RADIUS = 1.1  # degrees
MIN_SHARE = {"iras_akari": 0.02, "j0250": 0.003, "j0301": 0.003}  # of the orbits, below this a chip is not worth fetching


def family(target):
    """Orbits to cover, after pointing the tangent plane at them."""
    rng = np.random.default_rng(1)
    if target == "iras_akari":
        return orbits.draw(TRACK_ORBITS, rng)
    return one_point.draw(one_point.TARGETS[target].use(), 4 * TRACK_ORBITS, rng)


def query(kind, last_night):
    ra, dec = orbits.CENTRE
    body = {"outfields": FIELDS, "search": [
        ["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", kind], ["exposure", 20, 2000],
        ["ra_center", ra - 2.2, ra + 2.2], ["dec_center", dec - 1.8, dec + 1.8], ["caldat", "2012-08-01", last_night]]}
    r = requests.post(f"{API}/adv_search/find/?limit=5000", json=body, timeout=60)
    r.raise_for_status()
    return {Path(x["archive_filename"]).name.replace("_ood_", "_ooi_"): x for x in r.json() if x.get("archive_filename")}


def one_copy_each(images, masks):
    copies = defaultdict(dict)
    for name in images.keys() & masks.keys():
        key, rest = name.split("_ooi_")
        copies[key][re.split(r"[_.]", rest)[1]] = name
    return {key: min(c.items(), key=lambda v: COPIES.index(v[0]) if v[0] in COPIES else len(COPIES))[1] for key, c in copies.items()}


def track(mjd, orb):
    return orbits.predict(orb, np.full(orb.shape[1], mjd))


def headers(md5, path, pool, tries=4):
    if path.exists():
        return json.loads(path.read_text())
    ip, session = pool.acquire()
    ok = False
    try:
        r = session.get(f"{API}/header/{md5}/?format=json", timeout=(15, 45))
        r.raise_for_status()
        path.write_text(json.dumps(r.json()))
        ok = True
    except requests.RequestException as error:
        if tries == 1:
            print("no header for", path.name, error)
            return None
    finally:
        pool.release(ip, ok=ok)
    return headers(md5, path, pool, tries - 1)


def chips_hit(hdr, orb, least):
    """[HDU number, chip name, share of the orbits on it] for the chips the family crossed."""
    mjd = hdr[0]["MJD-OBS"] + hdr[0]["EXPTIME"] / 2 / 86400
    ra, dec = orbits.to_sky(*track(mjd, orb))
    hits = []
    for i, h in enumerate(hdr[1:], 1):
        card = fits.Header({k: v for k, v in h.items() if v is not None and re.match(r"(CTYPE|CRVAL|CRPIX|CD\d|PV\d|CUNIT|RADESYS|EQUINOX)", k)})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wcs = WCS(card)
            cx, cy = wcs.wcs_pix2world(1024, 2048, 0)
            near = np.hypot((ra - cx) * np.cos(np.radians(dec)), dec - cy) < 0.2
            if not near.any():
                continue
            x, y = wcs.wcs_world2pix(ra[near], dec[near], 0)
        share = ((x > 0) & (x < 2046) & (y > 0) & (y < 4094)).sum() / len(ra)
        if share >= least:
            hits.append([i, h["EXTNAME"], round(float(share), 4)])
    return hits


def plan(target, last_night):
    raw = DATA / target / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    orb = family(target)
    with cf.ThreadPoolExecutor(2) as ex:
        images, masks = ex.map(lambda k: query(k, last_night), ("image", "dqmask"))
    near = {}
    for key, name in one_copy_each(images, masks).items():
        im = images[name]
        x, y = track(orbits.Time(im["dateobs_center"].split("+")[0]).mjd, orb)
        cx, cy = orbits.to_plane(im["ra_center"], im["dec_center"])
        if im["ifilter"] and im["ifilter"][:2] in ("g ", "r ", "i ", "z ", "Y ") and (np.hypot(x - cx, y - cy) < FIELD_RADIUS * 3600).any():
            near[key] = name
    with ArchivePool(per_host=8) as pool, cf.ThreadPoolExecutor(min(24, pool.capacity)) as ex:
        hdrs = dict(zip(near, ex.map(lambda k: headers(images[near[k]]["md5sum"], raw / f"{k}_hdr.json", pool), near)))
    rows = [[key, images[near[key]], masks[near[key]], hits] for key in sorted(near) if hdrs[key] and (hits := chips_hit(hdrs[key], orb, MIN_SHARE[target]))]
    (DATA / target / "plan.json").write_text(json.dumps(rows, indent=1))
    jobs = cross_archive.modal_jobs(wanted(rows), raw)
    print(f"{len(near)} exposures near the track, {len(rows)} with chips on it, {sum(len(r[3]) for r in rows)} chips")
    print(f"archive estimate {cross_archive.archive_bytes(jobs) / 1e6:.0f} MB, headers so far "
          f"{sum(p.stat().st_size for p in raw.glob('*_hdr.json')) / 1e6:.0f} MB")


def wanted(rows):
    return [[key, im, mk, [[i, ext] for i, ext, _ in hits]] for key, im, mk, hits in rows]


def fetch(target, max_gb):
    home, raw = DATA / target, DATA / target / "raw"
    rows = wanted(json.loads((home / "plan.json").read_text()))
    cross_archive.ROOT, cross_archive.RAW = home, raw
    estimate = cross_archive.archive_bytes(cross_archive.modal_jobs(rows, raw))
    if estimate > max_gb * 1e9:
        raise SystemExit(f"{estimate / 1e9:.2f} GB is over the approved {max_gb} GB")
    batch = len(rows) if estimate > cross_archive.MODAL_THRESHOLD else 24  # Modal starts new workers for every call
    for i in range(0, len(rows), batch):
        cross_archive.fetch(rows[i:i + batch], total_bytes=estimate)
    print("chips and masks on disk:", len(list(raw.glob("*_img.fits"))), len(list(raw.glob("*_dqm.fits"))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=["plan", "fetch"])
    ap.add_argument("--target", choices=list(MIN_SHARE), default="iras_akari")
    ap.add_argument("--last-night", default="2018-12-31")
    ap.add_argument("--max-gb", type=float, default=0)
    args = ap.parse_args()
    plan(args.target, args.last_night) if args.step == "plan" else fetch(args.target, args.max_gb)
