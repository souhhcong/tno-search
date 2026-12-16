"""Known distant objects (MPC Distant.txt) on HSC-SSP in-band CCD frames: two-body positions for screening.

python -B scripts/planet_x2/known_slow.py   -> data/planet_x2/hsc/ssp/known/on_frames.csv (object, visit, ccd, mjd, dist, rate)
Positions are two-body from the MPC elements (good to a few arcmin over a decade); confirm with SkyBoT before use.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
codepaths.add()
import ssp_bright as B

HOME = Path(__file__).resolve().parents[2] / "data/planet_x2/hsc/ssp/known"
EPS = np.radians(23.4392911)
K = 0.01720209895          # Gauss constant, rad/day


def unpack_epoch(s):
    c = {"I": 1800, "J": 1900, "K": 2000}[s[0]]
    y = c + int(s[1:3])
    dec = lambda ch: int(ch) if ch.isdigit() else ord(ch) - 55
    from astropy.time import Time
    return Time(f"{y}-{dec(s[3]):02d}-{dec(s[4]):02d}").mjd


def read_mpcorb(path):
    rows = []
    for l in open(path, encoding="latin-1"):
        if len(l) < 160 or not l[0].strip():
            continue
        try:
            rows.append(dict(H=float(l[8:13] or "nan"), epoch=unpack_epoch(l[20:25]), M=float(l[26:35]), w=float(l[37:46]),
                             node=float(l[48:57]), inc=float(l[59:68]), e=float(l[70:79]), a=float(l[92:103]),
                             name=l[166:194].strip()))
        except ValueError:
            continue
    return pd.DataFrame(rows)


def helio_eq(el, mjd):
    """Heliocentric equatorial positions (AU), arrays over objects for one time."""
    n = K / el.a.values ** 1.5
    M = np.radians(el.M.values) + n * (mjd - el.epoch.values)
    e = el.e.values
    E = M.copy()
    for _ in range(30):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    x = el.a.values * (np.cos(E) - e)
    y = el.a.values * np.sqrt(1 - e * e) * np.sin(E)
    w, O, i = (np.radians(el[k].values) for k in ("w", "node", "inc"))
    cw, sw, cO, sO, ci, si = np.cos(w), np.sin(w), np.cos(O), np.sin(O), np.cos(i), np.sin(i)
    X = (cw * cO - sw * sO * ci) * x + (-sw * cO - cw * sO * ci) * y
    Y = (cw * sO + sw * cO * ci) * x + (-sw * sO + cw * cO * ci) * y
    Z = (sw * si) * x + (cw * si) * y
    return np.c_[X, Y * np.cos(EPS) - Z * np.sin(EPS), Y * np.sin(EPS) + Z * np.cos(EPS)]


def earth_helio(mjd):
    from astropy.time import Time
    from astropy.coordinates import get_body_barycentric
    t = Time(mjd, format="mjd", scale="tdb")
    e, s = get_body_barycentric("earth", t), get_body_barycentric("sun", t)
    return np.array([(e.x - s.x).to("au").value, (e.y - s.y).to("au").value, (e.z - s.z).to("au").value])


def main():
    el = read_mpcorb(HOME / "Distant.txt")
    el = el[(el.a > 0) & (el.e < 1)]
    print(len(el), "objects with elliptic orbits")
    inv = B.inventory()
    inv["night"] = B.night_of(inv.mjd.values)
    out = []
    for nt, g in inv.groupby("night"):
        t = float(g.mjd.median())
        P = helio_eq(el, t)
        G = P - earth_helio(t)
        d = np.linalg.norm(G, axis=1)
        far = d > 40
        if not far.any():
            continue
        u = G[far] / d[far, None]
        P2 = helio_eq(el[far], t + 1 / 24) - earth_helio(t + 1 / 24)
        u2 = P2 / np.linalg.norm(P2, axis=1)[:, None]
        rate = np.degrees(np.arccos(np.clip((u * u2).sum(1), -1, 1))) * 3600
        ra, de = np.radians(g.ra2000.values), np.radians(g.dec2000.values)
        cu = np.c_[np.cos(de) * np.cos(ra), np.cos(de) * np.sin(ra), np.sin(de)]
        hits = cKDTree(cu).query_ball_point(u, np.radians(0.12))
        idx = np.flatnonzero(far)
        for j, h in enumerate(hits):
            for k in h:
                r = g.iloc[k]
                out.append(dict(name=el.name.values[idx[j]], H=el.H.values[idx[j]], dist=round(float(d[idx[j]]), 1),
                                rate=round(float(rate[j]), 2), night=int(nt), visit=int(r.visit), ccd=int(r.ccd), band=r.band,
                                mjd=float(r.mjd), layer=r.rerun, pointing=int(r.pointing)))
    df = pd.DataFrame(out)
    df.to_csv(HOME / "on_frames.csv", index=False)
    print(len(df), "object-frames;", df.name.nunique(), "objects")


if __name__ == "__main__":
    main()
