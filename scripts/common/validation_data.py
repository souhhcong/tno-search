"""Select an independent DES SN-S1 field for testing, and cache public DECam headers."""
import concurrent.futures as cf
import json
from pathlib import Path
import sys
import time

import requests
import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from s2_common import TARGET_FWHM

ROOT = Path("data/decam_single_season/validation_s1")
RAW = ROOT/"raw"
API = "https://astroarchive.noirlab.edu/api"
RA, DEC = 42.82, 0.0


def query(prod):
    path = RAW/f"{prod}.json"
    if not path.exists():
        payload = dict(outfields=["md5sum", "archive_filename", "ifilter", "exposure", "dateobs_center",
                                  "ra_center", "dec_center", "filesize"],
                       search=[["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", prod],
                               ["ra_center", RA-.06, RA+.06], ["dec_center", DEC-.06, DEC+.06],
                               ["caldat", "2016-10-10", "2016-12-10"], ["exposure", 89, 1000]])
        resp = requests.post(f"{API}/adv_search/find/?limit=1000", json=payload, timeout=90)
        resp.raise_for_status()
        path.write_text(json.dumps(resp.json()[1:]))
    return json.loads(path.read_text())


def header(entry, session=None):
    key, im, mk = entry
    path = RAW/f"{key}_hdr.json"
    if not path.exists():
        getter = session.get if session is not None else requests.get
        for attempt in range(4):
            try:
                resp = getter(f"{API}/header/{im['md5sum']}/?format=json", timeout=(15, 90))
                resp.raise_for_status()
                headers = resp.json()
                path.write_text(json.dumps(headers))
                break
            except (requests.RequestException, ValueError):
                if attempt == 3:
                    raise
                time.sleep(3)
    hdr = json.loads(path.read_text())
    seeing = np.median([h["FWHM"] for h in hdr[1:] if h.get("FWHM")])*.263
    im["mjd_obs"] = float(hdr[0]["MJD-OBS"]) + .5*float(hdr[0]["EXPTIME"])/86400
    return (key, im, mk, []) if seeing <= TARGET_FWHM else None


def main():
    RAW.mkdir(exist_ok=True, parents=True)
    images = query("image")
    masks = {Path(m["archive_filename"]).name.replace("_ood_", "_ooi_"): m for m in query("dqmask")}
    entries = {}
    for im in sorted(images, key=lambda im: im["archive_filename"]):
        name = Path(im["archive_filename"]).name
        if name in masks and im["ifilter"][0] in "riz":
            key = name.split("_ooi_")[0]
            entries[key] = (key, im, masks[name])
    print(len(images), len(masks), len(entries), flush=True)
    if not entries:
        raise ValueError("No paired exposures")
    with cf.ThreadPoolExecutor(5) as pool:
        plan = [e for e in pool.map(header, entries.values()) if e]
    print(len(plan), "usable", flush=True)
    (RAW/"plan.json").write_text(json.dumps(plan, indent=1))


if __name__ == "__main__":
    main()
