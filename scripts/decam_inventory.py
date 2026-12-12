"""Inventory of archival DECam instcal exposures in the southern Galactic bulge x ecliptic crossing.

Queries the NOIRLab Astro Data Archive for DECam InstCal images in RA 247.5-292.5 deg,
Dec -35..-10 deg, keeps |b|<15 and |beta|<15, then groups exposures into pointings
(friends-of-friends, 0.1 deg linking length on the exposure centre) and ranks
pointing-nights by number of exposures and time span, plus multi-night windows
(<= 10 days) for the same pointing.

Outputs (data/decam_bulge/):
  exposures.csv       every exposure that passed the sky cuts
  inventory.csv       one row per pointing x night (or pointing x 10-day window), ranked
Usage: decam_inventory.py [--refresh]
"""
import json
import os
import sys
import time
import urllib.request

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

API = "https://astroarchive.noirlab.edu/api"
OUT = "data/decam_bulge"
os.makedirs(OUT, exist_ok=True)
EXP_CSV = os.path.join(OUT, "exposures.csv")
FIELDS = ["md5sum", "archive_filename", "proposal", "ifilter", "exposure", "dateobs_center", "caldat",
          "ra_center", "dec_center", "seeing", "depth", "filesize", "OBJECT", "release_date"]


def post(url, payload):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    for attempt in range(5):
        try:
            return json.load(urllib.request.urlopen(req, timeout=600))
        except Exception as ex:  # noqa: BLE001
            print("retry", ex, flush=True)
            time.sleep(15 * (attempt + 1))
    raise RuntimeError("archive query failed")


def fetch_all():
    rows = []
    # split by RA strips to keep each response modest
    for ra0 in np.arange(247.5, 292.5, 4.5):
        r = post(f"{API}/adv_search/find/?limit=50000", {
            "outfields": FIELDS,
            "search": [["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", "image"],
                       ["ra_center", float(ra0), float(ra0 + 4.5)], ["dec_center", -35, -10],
                       ["exposure", 30, 2000]]})
        rows += r[1:]
        print(f"RA {ra0:.1f}-{ra0 + 4.5:.1f}: {len(r) - 1} exposures", flush=True)
    df = pd.DataFrame(rows).drop_duplicates("md5sum")
    return df


if os.path.exists(EXP_CSV) and "--refresh" not in sys.argv:
    df = pd.read_csv(EXP_CSV)
    df["band"] = df.band.fillna("?").astype(str)
else:
    df = fetch_all()
    df = df[df.ra_center.notna() & df.dec_center.notna()]
    c = SkyCoord(df.ra_center.values * u.deg, df.dec_center.values * u.deg)
    df["glon"] = c.galactic.l.deg
    df["glat"] = c.galactic.b.deg
    df["elat"] = c.barycentrictrueecliptic.lat.deg
    df = df[(df.glat.abs() < 15) & (df.elat.abs() < 15)].copy()
    df["mjd"] = Time(list(df.dateobs_center.str.rstrip("Z")), format="isot").mjd
    df["band"] = df.ifilter.fillna("?").astype(str).str[0]
    # keep latest processing version of each exposure
    df["expkey"] = df.archive_filename.map(lambda s: os.path.basename(s).split("_ooi_")[0])
    df = df.sort_values("archive_filename").drop_duplicates("expkey", keep="last")
    df.to_csv(EXP_CSV, index=False)
print(len(df), "exposures after |b|<15, |beta|<15 and dedup")

# ---- pointings: friends-of-friends on exposure centres (0.1 deg) ------------
xyz = SkyCoord(df.ra_center.values * u.deg, df.dec_center.values * u.deg).cartesian.xyz.value.T
tree = cKDTree(xyz)
pairs = tree.query_pairs(np.radians(0.1), output_type="ndarray")
n = len(df)
g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
_, lab = connected_components(g, directed=False)
df["pointing"] = lab
df["night"] = np.floor(df.mjd - 0.67).astype(int)   # CTIO local-noon boundary ~16 UT

rows = []
for (p, night), s in df.groupby(["pointing", "night"]):
    if len(s) < 3:
        continue
    span_h = (s.mjd.max() - s.mjd.min()) * 24
    rows.append(dict(kind="night", pointing=p, night=night, caldat=str(s.caldat.iloc[0])[:10],
                     ra=s.ra_center.median(), dec=s.dec_center.median(), glat=s.glat.median(), elat=s.elat.median(),
                     n_exp=len(s), n_nights=1, span_h=span_h, span_d=span_h / 24,
                     bands="".join(sorted(set(s.band))), band_counts=json.dumps(s.band.value_counts().to_dict()),
                     exptime_med=s.exposure.median(), exptime_sum=s.exposure.sum(),
                     seeing_med=s.seeing.median(), depth_med=s.depth.median(),
                     proposals=";".join(sorted(set(s.proposal.fillna("").astype(str)))),
                     objects=";".join(sorted(set(s.OBJECT.fillna("").astype(str))))[:120]))
# multi-night windows: for each pointing, best 10-day window starting at each night
for p, s in df.groupby("pointing"):
    nights = np.sort(s.night.unique())
    if len(nights) < 2:
        continue
    for n0 in nights:
        w = s[(s.night >= n0) & (s.night < n0 + 10)]
        if w.night.nunique() < 2 or len(w) < 4:
            continue
        rows.append(dict(kind="window10d", pointing=p, night=int(n0), caldat=str(w.caldat.min())[:10],
                         ra=w.ra_center.median(), dec=w.dec_center.median(), glat=w.glat.median(), elat=w.elat.median(),
                         n_exp=len(w), n_nights=int(w.night.nunique()), span_h=(w.mjd.max() - w.mjd.min()) * 24,
                         span_d=w.mjd.max() - w.mjd.min(),
                         bands="".join(sorted(set(w.band))), band_counts=json.dumps(w.band.value_counts().to_dict()),
                         exptime_med=w.exposure.median(), exptime_sum=w.exposure.sum(),
                         seeing_med=w.seeing.median(), depth_med=w.depth.median(),
                         proposals=";".join(sorted(set(w.proposal.fillna("").astype(str)))),
                         objects=";".join(sorted(set(w.OBJECT.fillna("").astype(str))))[:120]))
inv = pd.DataFrame(rows)
# score: single night needs >=2 h; reward exposures x sqrt(span) and total exposure time
inv["usable"] = ((inv.kind == "night") & (inv.span_h >= 2) & (inv.n_exp >= 6)) | \
                ((inv.kind == "window10d") & (inv.n_nights >= 3) & (inv.n_exp >= 6))
inv["score"] = np.sqrt(inv.exptime_sum / 90.0) * np.sqrt(np.minimum(inv.span_h, 10.0)) * inv.usable
inv = inv.sort_values(["usable", "score"], ascending=False)
inv.to_csv(os.path.join(OUT, "inventory.csv"), index=False)
print(f"{len(inv)} pointing-night / window rows; {int(inv.usable.sum())} usable")
pd.set_option("display.width", 250)
print(inv.head(40)[["kind", "pointing", "caldat", "ra", "dec", "glat", "elat", "n_exp", "n_nights", "span_h", "bands",
                    "exptime_med", "seeing_med", "depth_med", "proposals", "score"]].to_string(index=False))
