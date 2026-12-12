"""List public DECam, NSC DR2 and ZTF exposures in the Milky Way band near the ecliptic. Metadata only."""

import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from astropy.coordinates import ICRS, SkyCoord
from astropy_healpix import HEALPix

OUT = Path("data/plane_coverage")
API = "https://astroarchive.noirlab.edu/api/adv_search/find/"
ZTF = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
FIELDS = [
    "archive_filename", "ifilter", "exposure", "dateobs_center", "ra_center",
    "dec_center", "release_date", "proposal", "md5sum", "filesize",
]  # fmt: skip
B_MAX, BETA_MAX = 10, 30


def target():
    """Nside-64 cells with |b| < 10 deg and |ecliptic latitude| < 30 deg."""
    h = HEALPix(64, order="nested", frame=ICRS())
    c = h.healpix_to_skycoord(np.arange(h.npix))
    b, beta = c.galactic.b.deg, c.barycentrictrueecliptic.lat.deg
    ok = np.flatnonzero((abs(b) < B_MAX) & (abs(beta) < BETA_MAX))
    return h, ok, c[ok]


def retry(call, label):
    for attempt in range(5):
        try:
            return call()
        except Exception as ex:  # network and archive errors only reach here
            print(label, repr(ex)[:160], flush=True)
            if attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))


def decam(c):
    boxes = set()
    for a, d in zip(c.ra.deg, c.dec.deg):
        for da in (-2.2, 0, 2.2):
            for dd in (-2.2, 0, 2.2):
                x = (a + da / np.cos(np.radians(d))) % 360
                boxes.add((int(x // 10) * 10, int(np.floor((d + dd) / 10)) * 10))
    folder = OUT / "decam"
    folder.mkdir(exist_ok=True, parents=True)
    total = 0
    for a, d in sorted(boxes):
        path = folder / f"{a}_{d}.json"
        if not path.exists():
            rows = []
            while True:

                def page():
                    r = requests.post(
                        API,
                        params=dict(limit=10000, offset=len(rows), sort="md5sum"),
                        timeout=240,
                        json=dict(
                            outfields=FIELDS,
                            search=[
                                ["instrument", "decam"],
                                ["proc_type", "instcal"],
                                ["prod_type", "image"],
                                ["ra_center", a, a + 10],
                                ["dec_center", d, d + 10],
                                ["exposure", 20, 2000],
                            ],
                        ),
                    )
                    r.raise_for_status()
                    return r.json()[1:]

                new = retry(page, f"decam {a} {d}")
                rows += [[p[k] for k in FIELDS] for p in new]
                if len(new) < 10000:
                    break
            path.write_text(json.dumps(rows))
            time.sleep(0.3)
        total += len(json.loads(path.read_text()))
    print("DECam", len(boxes), "boxes", total, "rows", flush=True)


def nsc():
    path = OUT / "nsc_exposures.csv"
    if path.exists():
        return
    q = f"""SELECT exposure, instrument, ra, dec, glon, glat, mjd, filter, exptime, fwhm, depth95, depth10sig, nmeas
            FROM nsc_dr2.exposure WHERE glat BETWEEN -{B_MAX + 2} AND {B_MAX + 2}"""

    def get():
        # Data Lab's query service with its documented anonymous token. The TAP pool was exhausted.
        r = requests.get(
            "https://datalab.noirlab.edu/query/query",
            params={"sql": " ".join(q.split()), "ofmt": "csv", "async": "False"},
            headers={"X-DL-AuthToken": "anonymous.0.0.anon_access", "X-DL-TimeoutRequest": "300"},
            timeout=320,
        )
        r.raise_for_status()
        if not r.text.startswith("exposure"):
            raise ValueError(r.text[:200])
        return r.text

    path.write_text(retry(get, "nsc"))
    t = pd.read_csv(path)
    print("NSC", len(t), "rows", flush=True)


def ztf(c):
    folder = OUT / "ztf"
    folder.mkdir(exist_ok=True, parents=True)
    north = c[c.dec.deg > -33]
    cols = "field,ccdid,qid,ra,dec,obsdate,obsjd,filtercode,maglimit,seeing,infobits"
    for lo in sorted({int(x // 5) * 5 for x in north.ra.deg}):
        s = north[(north.ra.deg >= lo) & (north.ra.deg < lo + 5)]
        d0, d1 = s.dec.deg.min() - 4, s.dec.deg.max() + 4
        path = folder / f"{lo}.csv"
        if path.exists():
            continue

        def get():
            where = f"ra>={lo}+AND+ra<{lo + 5}+AND+dec>{d0:.1f}+AND+dec<{d1:.1f}+AND+ccdid=8+AND+qid=1+AND+filtercode=%27zr%27"
            r = requests.get(f"{ZTF}?WHERE={where}&COLUMNS={cols}&ct=csv", timeout=400)
            r.raise_for_status()
            return pd.read_csv(io.StringIO(r.text))

        t = retry(get, f"ztf {lo}")
        t.to_csv(path, index=False)
        print("ZTF RA", lo, len(t), flush=True)


if __name__ == "__main__":
    h, ok, c = target()
    OUT.mkdir(exist_ok=True, parents=True)
    print(len(ok), "cells", round(len(ok) * h.pixel_area.to_value("deg2")), "deg2", flush=True)
    for f in (lambda: decam(c), nsc, lambda: ztf(c)):
        try:
            f()
        except Exception as ex:
            print("FAILED", repr(ex)[:300], flush=True)
