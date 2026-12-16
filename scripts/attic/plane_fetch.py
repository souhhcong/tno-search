"""Fetch a DECaPS test field. Detectors are chosen by repeat coverage, never by object position."""

import concurrent.futures as cf
import json
import os
import sys
from pathlib import Path

import numpy as np
import requests
import validation_data as vd
from field_search import Field
from known_query import ccd_wcs
from scipy.ndimage import binary_dilation

ROOT = Path(os.environ.get("PLANE_ROOT", "data/plane_test"))
RAW = ROOT / "raw"
API = "https://astroarchive.noirlab.edu/api"
FIELDS = ["archive_filename", "ifilter", "exposure", "ra_center", "dec_center", "md5sum", "filesize", "dateobs_center"]
# Archive box, nights, patch (centre of one camera pointing, half width in degrees)
FIELDS_SKY = {
    "ed138": ((255.0, 262.0, -47.0, -43.0), ("160811", "160816", "160824", "160825", "160826"), (258.64, -44.90, 0.75)),
    "ixion": ((261.5, 268.0, -30.7, -26.5), ("170420", "170421", "170428", "170429", "170430"), (264.67, -28.59, 0.75)),
}
NAME = os.environ.get("PLANE_FIELD", "ed138")
BOX, NIGHTS, PATCH = FIELDS_SKY[NAME]
STEP = 1 / 60  # degrees
MIN_NIGHTS, PAD = 4, 8  # nights, arcmin allowed for motion


def query(kind):
    r = requests.post(
        f"{API}/adv_search/find/?limit=5000",
        timeout=240,
        json=dict(
            outfields=FIELDS,
            search=[["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", kind], ["proposal", "2016B-0279"],
                    ["ra_center", *BOX[:2]], ["dec_center", *BOX[2:]]],
        ),
    )  # fmt: skip
    r.raise_for_status()
    return [m for m in r.json()[1:] if Path(m["archive_filename"]).name[4:10] in NIGHTS]


def plan():
    RAW.mkdir(parents=True, exist_ok=True)
    vd.RAW, vd.TARGET_FWHM = RAW, 99
    masks = {Path(m["archive_filename"]).name.replace("_ood_", "_ooi_"): m for m in query("dqmask")}
    rows = {}
    for im in sorted(query("image"), key=lambda i: i["archive_filename"]):
        name = Path(im["archive_filename"]).name
        if name in masks and im["ifilter"][0] in "griz":
            key = name.split("_ooi_")[0]
            rows[key] = (key, im, masks[name])
    with cf.ThreadPoolExecutor(6) as pool:
        rows = [r for r in pool.map(vd.header, rows.values()) if r]
    ra = np.arange(BOX[0] - 1.5, BOX[1] + 1.5, STEP / np.cos(np.radians(BOX[3])))
    dec = np.arange(BOX[2] - 1.2, BOX[3] + 1.2, STEP)
    gx, gy = np.meshgrid(ra, dec)
    seen, boxes = {}, {}
    for key, *_ in rows:
        cover = seen.setdefault(key[4:10], np.zeros(gx.shape, bool))
        for i, h in enumerate(json.loads((RAW / f"{key}_hdr.json").read_text())[1:], 1):
            w, nx, ny = ccd_wcs(h)
            a, d = w.all_pix2world([0, nx, 0, nx], [0, 0, ny, ny], 0)
            hit = (gx > a.min()) & (gx < a.max()) & (gy > d.min()) & (gy < d.max())
            cover |= hit
            boxes[key, i, h["EXTNAME"]] = hit
    good = sum(c.astype(int) for c in seen.values()) >= MIN_NIGHTS
    good &= (abs(gx - PATCH[0]) * np.cos(np.radians(PATCH[1])) < PATCH[2]) & (abs(gy - PATCH[1]) < PATCH[2])
    pad = binary_dilation(good, np.ones((3, 3)), iterations=PAD)
    out = []
    for key, im, mk, _ in rows:
        want = [[i, e] for (k, i, e), hit in boxes.items() if k == key and (hit & pad).any()]
        if want:
            out.append([key, im, mk, want])
    (ROOT / "plan.json").write_text(json.dumps(out, indent=1))
    print("area on >= 4 nights: %.2f deg2" % (good.sum() * STEP**2))
    for key, im, _, want in out:
        print(key, im["ifilter"][0], im["exposure"], len(want), "CCDs")
    gb = sum(im["filesize"] * len(want) / 61 for _, im, _, want in out) / 1e9
    print(len(out), "images", sum(len(o[3]) for o in out), "CCDs, about %.1f GB" % gb)
    return out


def fetch(rows, workers=22, chunk=3):
    field = Field.__new__(Field)
    field.root, field.raw = ROOT, RAW
    jobs = []
    for key, im, mk, want in rows:
        for kind, meta, size in (("dqm", mk, 99), ("img", im, chunk)):
            need = [w for w in want if not field.path(key, w[1], kind).exists()]
            jobs += [(key, kind, meta["md5sum"], need[i : i + size]) for i in range(0, len(need), size)]
    print(len(jobs), "requests", flush=True)
    with cf.ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda j: field.retrieve(*j), jobs))
    print("done", flush=True)


if __name__ == "__main__":
    rows = json.loads((ROOT / "plan.json").read_text()) if (ROOT / "plan.json").exists() else plan()
    if "--fetch" in sys.argv:
        fetch(rows)
