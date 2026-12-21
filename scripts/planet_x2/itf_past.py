"""Test old unlinked MPC tracklets against a one-night candidate by fitting one bound orbit through both.

itf_search.py asks whether a sampled orbit passes within 60" of a tracklet. Years away, the samples are degrees
apart, so that test misses real matches. Here every geocentric distance and range rate is tried, the candidate's
sky rate is shifted to pass exactly through the tracklet, and the fit is scored on that shift and on the
tracklet's own rate: chi2 with 2 degrees of freedom (6 measurements, 4 unknowns). Two-body, light time ignored,
as in one_night_orbits.py.

Chance matches are measured with the same tracklets and candidates moved along and across the ecliptic.
Sensitivity is measured with simulated objects given the real tracklets' epochs, arcs and errors.
"""
import argparse
import datetime
import gzip
import sys

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import BarycentricTrueEcliptic, SkyCoord, get_body_barycentric_posvel
from astropy.time import Time

GM, AS, KMS = 2.9591220828559115e-4, 206264.806, 1731.46
MJD0 = None          # the candidate night, set from --mjd
SIG_V = 2.0          # arcsec/day, error on each rate component of the candidate
CUT = 9.21           # 99% of real matches for 2 degrees of freedom
MAG = (21.3, 24.3)   # candidates are r 22.6-22.7; other bands and large photometric errors allowed


def tracklets(path, years, box):
    """Unlinked CCD tracklets in a sky box: at least two positions, six minutes or more, split at gaps over 0.4 day."""
    ra0, ra1, de0, de1 = box
    years, start, rows = set(map(str, range(years[0], years[1] + 1))), {}, []
    with gzip.open(path, "rt", errors="replace") as lines:
        for s in lines:
            if len(s) < 80 or s[15:19] not in years or s[14] in "sSrRvVxX":
                continue
            try:
                ra = 15*(int(s[32:34]) + float(s[35:37])/60 + float(s[38:44])/3600)
                de = (-1 if s[44] == "-" else 1)*(int(s[45:47]) + float(s[48:50])/60 + float(s[51:56])/3600)
                if not (ra0 <= ra <= ra1 and de0 <= de <= de1):
                    continue
                k = s[15:22]
                if k not in start:
                    start[k] = (datetime.date(int(k[:4]), int(k[5:7]), 1) - datetime.date(1858, 11, 17)).days - 1
                mag = s[65:70].strip()
                rows.append((s[:12].strip(), s[77:80], start[k] + float(s[23:32]), ra, de, float(mag) if mag else np.nan, s[70]))
            except ValueError:
                continue
    o = pd.DataFrame(rows, columns="id code mjd ra dec mag band".split()).sort_values(["id", "code", "mjd"], ignore_index=True)
    part = (o.groupby(["id", "code"]).mjd.diff() > .4).cumsum()
    out = []
    for (i, code, _), g in o.groupby(["id", "code", part]):
        t = (g.mjd.values - g.mjd.mean())*24
        if len(g) < 2 or t[-1] - t[0] < .1:
            continue
        x, y = (g.ra.values - g.ra.mean())*np.cos(np.radians(g.dec.mean()))*3600, (g.dec.values - g.dec.mean())*3600
        st = (t**2).sum()
        vx, vy = (t*x).sum()/st, (t*y).sum()/st
        rms = np.sqrt(np.mean((x - vx*t)**2 + (y - vy*t)**2))
        out.append((i, code, len(g), g.mjd.mean(), g.ra.mean(), g.dec.mean(), t[-1] - t[0], np.sqrt(st), vx, vy, np.hypot(vx, vy), rms,
                    g.mag.median(), g.band.iloc[0]))
    return pd.DataFrame(out, columns="id code n mjd ra dec span_h st vra vdec rate rms mag band".split())


def earth(mjd):
    t = Time(np.atleast_1d(mjd), format="mjd", scale="utc")
    (pe, ve), (ps, vs) = get_body_barycentric_posvel("earth", t), get_body_barycentric_posvel("sun", t)
    return (pe - ps).xyz.to(u.AU).value.T, (ve - vs).xyz.to(u.AU/u.day).value.T


def basis(ra, de):
    ra, de = np.radians(ra), np.radians(de)
    return (np.array([np.cos(de)*np.cos(ra), np.cos(de)*np.sin(ra), np.sin(de)]), np.array([-np.sin(ra), np.cos(ra), 0.]),
            np.array([-np.sin(de)*np.cos(ra), -np.sin(de)*np.sin(ra), np.cos(de)]))


def state(c, d, rdot, ve, vn):
    uh, eh, nh = basis(c["ra"], c["dec"])
    R, V = (x[0] for x in earth(MJD0))
    d = np.asarray(d)[:, None]
    return R + d*uh, V + d*(np.asarray(ve)[:, None]*eh + np.asarray(vn)[:, None]*nh)/AS + np.asarray(rdot)[:, None]*uh


def elements(r, v):
    rn = np.linalg.norm(r, axis=1)
    a = 1/(2/rn - (v**2).sum(1)/GM)
    h = np.cross(r, v)
    e = np.linalg.norm(np.cross(v, h)/GM - r/rn[:, None], axis=1)
    inc = np.degrees(np.arccos((h[:, 2]*0.9174820621 - h[:, 1]*0.3977771559)/np.linalg.norm(h, axis=1)))
    return a, e, inc


def move(r, v, dt):
    """Two-body position after dt days. Only for bound orbits."""
    rn = np.linalg.norm(r, axis=1)
    a = 1/(2/rn - (v**2).sum(1)/GM)
    n = np.sqrt(GM/a**3)
    ec, es = 1 - rn/a, (r*v).sum(1)/np.sqrt(GM*a)
    x = M = n*dt
    for _ in range(30):
        step = (x - ec*np.sin(x) + es*(1 - np.cos(x)) - M)/(1 - ec*np.cos(x) + es*np.sin(x))
        x = x - step
        if np.abs(step).max() < 1e-13:
            break
    return (1 - a/rn*(1 - np.cos(x)))[:, None]*r + (dt - (x - np.sin(x))/n)[:, None]*v


def offsets(p, E, ra, de):
    """East and north offsets (arcsec, tangent plane) of p seen from E, relative to ra, de."""
    uh, eh, nh = basis(ra, de)
    g = p - E
    z = g @ uh
    return np.c_[g @ eh, g @ nh]/np.where(z > 0, z, np.nan)[:, None]*AS


GRID = [x.ravel() for x in np.meshgrid(1/np.linspace(1/90, 1/20, 160), np.linspace(-6, 6, 61)/KMS, indexing="ij")]


def score(c, T):
    """Best fit of candidate c with every tracklet in T (mjd, ra, dec, vra, vdec in arcsec/h, sig_rate)."""
    d, rdot = GRID
    one = np.ones(len(d))
    S = [state(c, d, rdot, one*(c["ve"] + a), one*(c["vn"] + b)) for a, b in ((0, 0), (1, 0), (0, 1))]
    ok = elements(*S[0])[0] > 0
    for r, v in S[1:]:
        ok &= elements(r, v)[0] > 0
    d, rdot, S = d[ok], rdot[ok], [(r[ok], v[ok]) for r, v in S]
    E0, _ = earth(T.mjd.values)
    E1, _ = earth(T.mjd.values + 1/24)
    out = []
    for k, t in enumerate(T.itertuples()):
        P0, P1 = ([offsets(move(r, v, t.mjd + h - MJD0), E, t.ra, t.dec) for r, v in S] for h, E in ((0, E0[k]), (1/24, E1[k])))
        x0, W0 = P0[0], P1[0] - P0[0]
        J = np.stack([P0[1] - P0[0], P0[2] - P0[0]], 2)                    # d(position)/d(rate)
        JW = np.stack([P1[1] - P0[1] - W0, P1[2] - P0[2] - W0], 2)
        det = J[:, 0, 0]*J[:, 1, 1] - J[:, 0, 1]*J[:, 1, 0]
        dv = -np.c_[J[:, 1, 1]*x0[:, 0] - J[:, 0, 1]*x0[:, 1], J[:, 0, 0]*x0[:, 1] - J[:, 1, 0]*x0[:, 0]]/det[:, None]
        W = W0 + np.einsum("nij,nj->ni", JW, dv)
        chi = ((dv/SIG_V)**2).sum(1) + (((W - [t.vra, t.vdec])/t.sig_rate)**2).sum(1)
        chi = np.where(np.isfinite(chi), chi, np.inf)
        best = dict(chi2=np.inf)
        near = np.flatnonzero(chi < max(30, chi.min() + 1))
        if len(near):
            r, v = state(c, d[near], rdot[near], c["ve"] + dv[near, 0], c["vn"] + dv[near, 1])
            a, e, inc = elements(r, v)
            good = (a > 0) & (inc < 90) & (a*(1 - e) > 15)
            if good.any():
                i = np.flatnonzero(good)[np.argmin(chi[near][good])]
                j = near[i]
                best = dict(chi2=chi[j], d=d[j], rdot_kms=rdot[j]*KMS, dve=dv[j, 0], dvn=dv[j, 1], a=a[i], e=e[i], inc=inc[i],
                            q=a[i]*(1 - e[i]), pred_vra=W[j, 0], pred_vdec=W[j, 1])
        out.append(best)
    return pd.DataFrame(out, index=T.index)


def shifted(c, dlon, dlat):
    """The candidate moved on the sky, keeping its rate."""
    p = SkyCoord(c["ra"]*u.deg, c["dec"]*u.deg).transform_to(BarycentricTrueEcliptic())
    q = SkyCoord(p.lon + dlon*u.deg, p.lat + dlat*u.deg, frame=BarycentricTrueEcliptic()).icrs
    return dict(c, ra=q.ra.deg, dec=q.dec.deg)


def simulate(c, mc, T, rng, n):
    """True orbits of the candidate's family, measured at real tracklets' epochs with their errors."""
    m = mc.iloc[rng.integers(0, len(mc), n)]
    t = T.iloc[rng.integers(0, len(T), n)].reset_index(drop=True)
    E0, _ = earth(t.mjd.values)
    E1, _ = earth(t.mjd.values + 1/24)
    r, v = m[["rx", "ry", "rz"]].values, m[["vx", "vy", "vz"]].values
    rows = []
    for k in range(n):
        g = move(r[k:k+1], v[k:k+1], t.mjd[k] - MJD0)[0] - E0[k]
        g /= np.linalg.norm(g)
        ra, de = np.degrees(np.arctan2(g[1], g[0])) % 360, np.degrees(np.arcsin(g[2]))
        w = offsets(move(r[k:k+1], v[k:k+1], t.mjd[k] + 1/24 - MJD0), E1[k], ra, de)[0]
        s = t.sig_rate[k]
        rows.append(dict(mjd=t.mjd[k], ra=ra + rng.normal(0, .3)/3600, dec=de + rng.normal(0, .3)/3600,
                         vra=w[0] + rng.normal(0, s), vdec=w[1] + rng.normal(0, s), sig_rate=s, true_d=m.d.values[k]))
    return pd.DataFrame(rows)


def main():
    global MJD0
    ap = argparse.ArgumentParser()
    ap.add_argument("--mjd", type=float, required=True, help="time of the candidate positions")
    ap.add_argument("--itf", default="data/decam_single_season/mpc_itf/itf.txt.gz")
    ap.add_argument("--years", type=int, nargs=2, default=(2012, 2026))
    ap.add_argument("--box", type=float, nargs=4, default=(45, 118, 2, 30), help="RA and Dec limits in degrees")
    ap.add_argument("--cand", action="append", required=True, help="NAME:RA:DEC:VE:VN:orbit_mc.csv")
    ap.add_argument("--fakes", type=int, default=300)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    MJD0 = a.mjd
    T = tracklets(a.itf, a.years, a.box)
    # Rate error from the arc: at least 0.3" per position, more if the positions scatter more about a line.
    T["sig_rate"] = np.maximum(.3, T.rms)/T.st
    print(f"{len(T)} tracklets in the region")
    T = T[(T.rate - 3*T.sig_rate < 6.5) & (T.sig_rate < 3) & (T.mag.between(*MAG) | T.mag.isna())].reset_index(drop=True)
    print(f"{len(T)} slow enough, bright as expected and with a usable rate; median rate error {T.sig_rate.median():.2f}\"/h")
    sys.stdout.flush()
    shifts = [(x, y) for x in range(-7, 8) for y in range(-2, 3) if (x, y) != (0, 0)]
    found = []
    for spec in a.cand:
        name, ra, dec, ve, vn, path = spec.rsplit(":", 5)
        c = dict(ra=float(ra), dec=float(dec), ve=float(ve), vn=float(vn))
        mc = pd.read_csv(path)
        mc = mc[mc.inc < 90]
        F = simulate(c, mc, T, np.random.default_rng(20261214), a.fakes)
        f = score(c, F)
        print(f"\n== {name}: simulated objects recovered {(f.chi2 < CUT).sum()} of {len(F)}", flush=True)
        s = score(c, T)
        hits = s.chi2 < CUT
        ctrl = [score(shifted(c, *x), T).chi2.values for x in shifts]
        counts, sharp = [(x < CUT).sum() for x in ctrl], (T.sig_rate < .2).values
        print(f"real tracklets matching: {hits.sum()}; chance, {len(ctrl)} shifted copies: mean {np.mean(counts):.1f}, range {min(counts)}-{max(counts)}")
        b = s.chi2[sharp].min()
        print(f"best of {sharp.sum()} with a precise rate: chi2 {b:.2f}, matched or beaten in {np.mean([x[sharp].min() <= b for x in ctrl]):.0%} of shifted copies")
        R = pd.concat([T, s], axis=1).sort_values("chi2")
        R.insert(0, "cand", name)
        found.append(R)
        cols = ["id", "code", "mjd", "ra", "dec", "n", "span_h", "mag", "band", "vra", "vdec", "sig_rate", "chi2", "d", "a", "e", "inc", "pred_vra", "pred_vdec"]
        print(R.head(max(12, hits.sum())).reindex(columns=cols).round(2).to_string(index=False), flush=True)
    pd.concat(found).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
