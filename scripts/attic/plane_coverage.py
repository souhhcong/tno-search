"""Which parts of the Milky Way band hold enough public images to link a bright, distant object?

For every cell an object on a circular prograde orbit passes through the cell centre at mid-window. A night
counts when an exposure deep enough for the target covers the object's own position that night. Archive
metadata only: chip gaps, masks and weather are ignored, so areas are upper limits.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord, get_body_barycentric
from astropy.time import Time
from plane_exposures import OUT, target

WINDOW, TODAY = 60.0, "2026-12-12"
BANDS = "grizYV"
# Object magnitude in each band minus V for a moderately red surface. No dust: it lies beyond the object.
COLOR = dict(g=0.35, r=-0.25, i=-0.45, z=-0.55, Y=-0.60, V=-0.20)
CASES = {"bright": (45.0, 20.5), "target": (60.0, 21.75), "far": (90.0, 23.5)}  # H_V = 4
EPS = np.radians(23.43928)


def decam():
    best = {}
    for f in sorted((OUT / "decam").glob("*.json")):
        for name, filt, exp, date, ra, dec, rel, prop, md5, size in json.loads(f.read_text()):
            stem, band = Path(name).name, (filt or " ")[0]
            if "_ooi_" in stem and band in BANDS and date and rel and rel[:10] <= TODAY and ra is not None:
                key = stem.split("_ooi_")[0]
                if key not in best or stem > best[key][0]:
                    best[key] = (stem, key, ra, dec, date.rstrip("Z"), band, exp, prop, size)
    t = pd.DataFrame(best.values(), columns="stem key ra dec date band exp prop size".split())
    t["mjd"] = Time(list(t.date), format="isot").mjd
    return t


def depths(t):
    """Measured 95% depth where NSC DR2 has the exposure, else band, time and local crowding."""
    n = pd.read_csv(OUT / "nsc_exposures.csv")
    n = n[(n.instrument == "c4d") & (n.depth95 > 15) & (n.depth95 < 27)].copy()
    n["band"] = n["filter"].str[0]
    n["key"] = n.exposure.str.split("_ooi_").str[0]
    n["norm"] = n.depth95 - 1.25 * np.log10(n.exptime / 30)
    n = n[n.band.isin(list(BANDS))]
    base = n.groupby("band").norm.median()
    n["resid"] = n.norm - n.band.map(base)
    c = SkyCoord(t.ra.values * u.deg, t.dec.values * u.deg)
    s = SkyCoord(n.ra.values * u.deg, n.dec.values * u.deg)
    from scipy.spatial import cKDTree

    tree = cKDTree(s.cartesian.xyz.value.T)
    near = tree.query_ball_point(c.cartesian.xyz.value.T, np.radians(3))
    r = n.resid.values
    local = np.array([np.median(r[q]) if len(q) >= 5 else np.nan for q in near])
    b = np.abs(c.galactic.b.deg)
    fallback = np.array([np.median(r[np.abs(np.abs(n.glat.values) - k) < 1]) for k in np.arange(13)])
    local = np.where(np.isfinite(local), local, fallback[np.clip(b.round().astype(int), 0, 12)])
    model = t.band.map(base).values + 1.25 * np.log10(t.exp / 30) + local
    known = t.key.map(n.drop_duplicates("key").set_index("key").depth95)
    check = (model - known).dropna()
    print("NSC base depths at 30 s", base.round(2).to_dict())
    print(f"depth measured for {known.notna().mean():.0%}, model error {check.median():+.2f} +- {1.4826 * (check - check.median()).abs().median():.2f} mag")
    return known.fillna(model).values


def earth(mjd):
    t = Time(np.asarray(mjd, float), format="mjd")
    p = (get_body_barycentric("earth", t) - get_body_barycentric("sun", t)).xyz.to_value(u.au).T
    m = np.array([[1, 0, 0], [0, np.cos(EPS), np.sin(EPS)], [0, -np.sin(EPS), np.cos(EPS)]])
    return p @ m.T, m


def paths(v, d, e0, dt, e):
    """Unit vectors toward an object at heliocentric distance d seen along v at mid-window."""
    k = v @ e0
    x = v * (-k + np.sqrt(k * k - e0 @ e0 + d * d)) + e0
    a = 2 * np.pi / (d**1.5 * 365.25) * dt
    r = np.stack([x[0] * np.cos(a) - x[1] * np.sin(a), x[0] * np.sin(a) + x[1] * np.cos(a), np.full_like(a, x[2])], 1) - e
    return r / np.linalg.norm(r, axis=1)[:, None]


def scan(cells, t, dist, good, radius):
    """Best 60-day window for each cell: nights, nights with a 20-minute pair, start, exposures."""
    from scipy.spatial import cKDTree

    t = t[good].sort_values("mjd")
    mjd = t.mjd.values
    night = np.floor(mjd - 0.625).astype(int)
    e, m = earth(mjd)
    xyz = SkyCoord(t.ra.values * u.deg, t.dec.values * u.deg).cartesian.xyz.value.T @ m.T
    v = cells.cartesian.xyz.value.T @ m.T
    grid = np.arange(mjd.min() - 30, mjd.max() + 30, 15.0)
    eg, _ = earth(grid)
    near = cKDTree(xyz).query_ball_point(v, np.radians(radius + 2.5))
    out = np.zeros((len(v), 5))
    for i, q in enumerate(near):
        q = np.array(sorted(q), int)
        if not len(q):
            continue
        top = (0, 0, 0)
        lo = np.searchsorted(mjd[q], grid - WINDOW / 2)
        hi = np.searchsorted(mjd[q], grid + WINDOW / 2)
        for g in np.flatnonzero(hi > lo):
            s = q[lo[g] : hi[g]]
            if len(np.unique(night[s])) < max(2, top[0]):
                continue
            p = paths(v[i], dist, eg[g], mjd[s] - grid[g], e[s])
            s = s[(p * xyz[s]).sum(1) > np.cos(np.radians(radius))]
            if not len(s):
                continue
            ns = np.unique(night[s])
            pairs = sum(np.ptp(mjd[s][night[s] == k]) > 20 / 1440 for k in ns)
            if (len(ns), pairs, len(s)) > top:
                top = (len(ns), pairs, len(s))
                out[i] = [len(ns), pairs, grid[g], len(s), np.ptp(mjd[s])]
    return out


def main():
    h, ok, cells = target()
    area = h.pixel_area.to_value("deg2")
    g = cells.galactic
    lon = cells.barycentrictrueecliptic
    table = pd.DataFrame(dict(cell=ok, ra=cells.ra.deg, dec=cells.dec.deg, l=g.l.deg, b=g.b.deg, beta=lon.lat.deg))
    print(f"target sky {len(ok) * area:.0f} deg2")
    t = decam()
    t["depth"] = depths(t)
    t.to_csv(OUT / "decam_exposures.csv", index=False)
    print(len(t), "public DECam exposures")
    sources = [("decam", t, 0.95)]
    files = sorted((OUT / "ztf").glob("*.csv"))
    if files:
        z = pd.concat([pd.read_csv(f) for f in files])
        z = z[z.maglimit > 0].copy()
        z["mjd"] = z.obsjd.astype(float) - 2400000.5
        z["band"], z["depth"] = "r", z.maglimit
        print(len(z), "ZTF r exposures, median limit", round(z.maglimit.median(), 2))
        sources.append(("ztf", z, 3.4))
    for name, s, radius in sources:
        for case, (dist, vmag) in CASES.items():
            good = s.depth.values >= vmag + s.band.map(COLOR).values
            if good.sum() < 10:
                print(name, case, "no exposures deep enough")
                continue
            r = scan(cells, s, dist, good, radius)
            for k, col in enumerate(("nights", "pairs", "mid", "n", "span")):
                table[f"{name}_{case}_{col}"] = r[:, k]
            print(f"{name} {case}: {dist:.0f} AU V={vmag}, {good.sum()} exposures. deg2 with >= N nights in {WINDOW:.0f} d:", {k: round((r[:, 0] >= k).sum() * area) for k in (3, 4, 5, 7, 10)}, "| >= 3 nights with pairs:", round((r[:, 1] >= 3).sum() * area), flush=True)
    table.to_csv(OUT / "cells.csv", index=False)


if __name__ == "__main__":
    sys.exit(main())
