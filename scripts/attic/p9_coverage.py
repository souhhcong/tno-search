"""How much of the Planet Nine target region has DECam data the shift-and-stack search can use?

A point is usable when some WINDOW-day window holds exposures on at least N separate nights.
Uses archive metadata only: field centre within 0.95 deg counts as covered (chip gaps and seeing are ignored),
so the areas are upper limits.
"""
import glob
import json
from pathlib import Path
import numpy as np
from astropy.coordinates import ICRS
from astropy.time import Time
from astropy_healpix import HEALPix
from scipy.spatial import cKDTree

OUT = Path("data/p9_coverage")
WINDOW, RADIUS, TODAY = 44., .95, "2026-12-12"
t = json.loads((OUT/"target.json").read_text())
best = {}
for f in glob.glob(str(OUT/"boxes/*.json")):
    for name, filt, exp, date, ra, dec, rel, prop, md5 in json.loads(Path(f).read_text()):
        stem = Path(name).name
        key = stem.split("_ooi_")[0]
        band = (filt or " ")[0]
        if "_ooi_" in stem and band in "griz" and exp >= 30 and date and rel and rel <= TODAY:
            best[key] = (ra, dec, date.rstrip("Z"), band, exp, prop)
rows = list(best.values())
ra, dec = np.radians([r[0] for r in rows]), np.radians([r[1] for r in rows])
xyz = np.c_[np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)]
mjd = Time([r[2] for r in rows], format="isot").mjd
night = np.floor(mjd-.625).astype(int)
band = np.array([r[3] for r in rows])
exp = np.array([r[4] for r in rows])
print(len(rows), "distinct public griz exposures >=30 s")

# 16 sample points in each nside-32 cell (nside 128, about 0.21 deg2 each)
h32, h128 = HEALPix(32, order="nested", frame=ICRS()), HEALPix(128, order="nested", frame=ICRS())

nest = np.asarray(HEALPix(32, order="ring").ring_to_nested(np.array(t["pixels"])))
pix = (nest[:, None]*16+np.arange(16)).ravel()
prob = np.repeat(np.array(t["prob"])/16, 16)
c = h128.healpix_to_skycoord(pix)
pts = c.cartesian.xyz.value.T
area = h128.pixel_area.to_value("deg2")
tree = cKDTree(xyz)
near = tree.query_ball_point(pts, 2*np.sin(np.radians(RADIUS)/2))


def window(sel):
    """Best window: most nights, then most exposure time. Returns nights, seconds, start, bands."""
    if not len(sel):
        return 0, 0., 0., ""
    s = np.array(sel)[np.argsort(mjd[sel])]
    m, n, e = mjd[s], night[s], exp[s]
    top = (0, 0., 0., "")
    for i in range(len(s)):
        if i and n[i] == n[i-1]:
            continue
        j = np.searchsorted(m, m[i]+WINDOW)
        u = len(np.unique(n[i:j]))
        if (u, e[i:j].sum()) > top[:2]:
            top = (u, float(e[i:j].sum()), float(m[i]), "".join(sorted(set(band[s][i:j]))))
    return top


def report(title, mask):
    w = [window([k for k in q if mask[k]]) for q in near]
    n = np.array([x[0] for x in w])
    print(title)
    for k in (1, 3, 4, 5, 6, 8, 10):
        ok = n >= k
        print(f"  >= {k:2d} nights: {ok.sum()*area:7.1f} deg2 of {len(n)*area:.0f}, share of all Planet Nine probability {prob[ok].sum()*100:5.2f}%")
    return w, n


w, n = report("any of g r i z", np.ones(len(rows), bool))
report("r i z only (as the current search)", band != "g")
report("exposures >= 60 s, r i z", (band != "g") & (exp >= 60))
ok = np.flatnonzero(n >= 5)
json.dump([dict(ra=float(c.ra.deg[i]), dec=float(c.dec.deg[i]), prob=float(prob[i]), nights=int(w[i][0]), seconds=w[i][1],
                start=w[i][2], bands=w[i][3]) for i in ok], (OUT/"usable.json").open("w"))
s = np.array([w[i][1] for i in ok])
print("usable points: exposure seconds percentiles 10/50/90", np.percentile(s, [10, 50, 90]).round() if len(s) else None)
# all nights ever, to see what longer windows would give
allnights = np.array([len(np.unique(night[q])) if q else 0 for q in near])
for k in (5, 10, 20):
    print(f"all years together, >= {k} nights: {(allnights >= k).sum()*area:.0f} deg2, {prob[allnights >= k].sum()*100:.2f}%")
