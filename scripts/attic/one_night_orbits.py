"""Monte Carlo of heliocentric orbits consistent with a one-night tracklet (position + sky rate), propagated
to later epochs to size a recovery search. Two-body (Sun only), light-time ignored, rates as measured.

Usage: python scripts/one_night_orbits.py --ra RA --dec DEC --mjd MJD --ve VE --vn VN [--sig-v 2.0] --targets MJD,MJD,...
"""
import argparse, numpy as np, pandas as pd
from astropy.time import Time
from astropy.coordinates import get_body_barycentric_posvel, SkyCoord, GeocentricTrueEcliptic
import astropy.units as u
from scipy.integrate import solve_ivp

GM = 2.9591220828559115e-4  # AU^3/day^2
AS = 206264.806

ap = argparse.ArgumentParser()
ap.add_argument("--ra", type=float, required=True); ap.add_argument("--dec", type=float, required=True)
ap.add_argument("--mjd", type=float, required=True)
ap.add_argument("--ve", type=float, required=True); ap.add_argument("--vn", type=float, required=True)
ap.add_argument("--sig-v", type=float, default=2.0, help="1-sigma error on each rate component, arcsec/day")
ap.add_argument("--n", type=int, default=4000)
ap.add_argument("--targets", type=str, required=True)
ap.add_argument("--out", type=str, default="")
a = ap.parse_args()

def helio_earth(mjd):
    t = Time(mjd, format="mjd", scale="utc")
    pe, ve = get_body_barycentric_posvel("earth", t); ps, vs = get_body_barycentric_posvel("sun", t)
    return (pe.xyz - ps.xyz).to(u.AU).value, (ve.xyz - vs.xyz).to(u.AU / u.day).value

ra, de = np.radians(a.ra), np.radians(a.dec)
uhat = np.array([np.cos(de) * np.cos(ra), np.cos(de) * np.sin(ra), np.sin(de)])
ehat = np.array([-np.sin(ra), np.cos(ra), 0.0])
nhat = np.array([-np.sin(de) * np.cos(ra), -np.sin(de) * np.sin(ra), np.cos(de)])
RE, VE = helio_earth(a.mjd)
rng = np.random.default_rng(1)
tgts = [float(x) for x in a.targets.split(",")]

rows = []
tries = 0
while len(rows) < a.n and tries < 200 * a.n:
    tries += 1
    d = rng.uniform(20, 90)                       # geocentric distance, AU
    rdot = rng.uniform(-6, 6) / 1731.46           # range rate, km/s -> AU/day
    ve = a.ve + rng.normal(0, a.sig_v); vn = a.vn + rng.normal(0, a.sig_v)
    r = RE + d * uhat
    v = VE + d * (ve * ehat + vn * nhat) / AS + rdot * uhat
    rn = np.linalg.norm(r); energy = 0.5 * v @ v - GM / rn
    if energy >= 0: continue                      # bound only
    sma = -GM / (2 * energy)
    h = np.cross(r, v); evec = np.cross(v, h) / GM - r / rn; e = np.linalg.norm(evec)
    q = sma * (1 - e)
    if q < 15: continue                           # TNO/centaur-like perihelion; excludes Jupiter-crossers
    inc = np.degrees(np.arccos(np.clip(h[2] / np.linalg.norm(h) * 0.9174820621 + 0 - h[1] / np.linalg.norm(h) * 0.3977771559, -1, 1)))  # ecliptic inclination
    sol = solve_ivp(lambda t, y: np.r_[y[3:], -GM * y[:3] / np.linalg.norm(y[:3]) ** 3], (0, max(tgts) - a.mjd),
                    np.r_[r, v], t_eval=[t - a.mjd for t in tgts], rtol=1e-10, atol=1e-12)
    rec = dict(d=d, rdot_kms=rdot * 1731.46, a=sma, e=e, q=q, inc=inc, rx=r[0], ry=r[1], rz=r[2], vx=v[0], vy=v[1], vz=v[2])
    for k, t in enumerate(tgts):
        Rk, _ = helio_earth(t); g = sol.y[:3, k] - Rk; g /= np.linalg.norm(g)
        rec[f"ra_{k}"] = np.degrees(np.arctan2(g[1], g[0])) % 360; rec[f"dec_{k}"] = np.degrees(np.arcsin(g[2]))
    rows.append(rec)

t = pd.DataFrame(rows)
print(f"{len(t)} bound orbits kept from {tries} draws; d {t.d.min():.0f}-{t.d.max():.0f} AU, a {t.a.quantile(.05):.0f}-{t.a.quantile(.95):.0f} AU (5-95%), "
      f"e median {t.e.median():.2f}, i median {t.inc.median():.0f} deg")
for k, tt in enumerate(tgts):
    ra_, de_ = t[f"ra_{k}"], t[f"dec_{k}"]
    lo, hi = np.percentile(ra_, [2.5, 97.5]); dlo, dhi = np.percentile(de_, [2.5, 97.5])
    cosd = np.cos(np.radians(de_.median()))
    print(f"{Time(tt, format='mjd').iso[:10]}: RA {ra_.median():.2f} [{lo:.2f},{hi:.2f}]  Dec {de_.median():.2f} [{dlo:.2f},{dhi:.2f}]  "
          f"95% box {(hi-lo)*cosd:.1f} x {dhi-dlo:.1f} deg = {(hi-lo)*cosd*(dhi-dlo):.1f} deg2")
if a.out: t.to_csv(a.out, index=False)
