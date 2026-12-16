"""For a one-night candidate: propagate a sample of the allowed (prograde) orbits from orbit_mc.csv to every night
of a season, then ask IRSA which ZTF zr frames cover the median predicted position each night. Reports the
positional spread per night, frame counts, and the signal a perfect orbit-guided stack could reach.

Usage: python scripts/orbit_track_frames.py --mc orbit_mc.csv --mjd0 MJD --mag 22.7 --start 2023-09-15 --end 2024-04-15 --out PREFIX
"""
import argparse, io, numpy as np, pandas as pd, requests, time
from astropy.time import Time
from astropy.coordinates import get_body_barycentric
import astropy.units as u
from scipy.integrate import solve_ivp
GM = 2.9591220828559115e-4
ap = argparse.ArgumentParser()
ap.add_argument("--mc", required=True); ap.add_argument("--mjd0", type=float, required=True)
ap.add_argument("--mag", type=float, required=True); ap.add_argument("--start", required=True); ap.add_argument("--end", required=True)
ap.add_argument("--n-orbits", type=int, default=300); ap.add_argument("--out", required=True)
a = ap.parse_args()
t = pd.read_csv(a.mc); t = t[t.inc < 90].sample(min(a.n_orbits, (t.inc < 90).sum()), random_state=0)
nights = np.arange(Time(a.start).mjd, Time(a.end).mjd + 1) + 0.3  # ~local midnight at Palomar
E = np.array([(get_body_barycentric("earth", Time(m, format="mjd")) - get_body_barycentric("sun", Time(m, format="mjd"))).xyz.to(u.AU).value for m in nights])
pos = []
for _, r in t.iterrows():
    y0 = np.array([r.rx, r.ry, r.rz, r.vx, r.vy, r.vz]); dts = nights - a.mjd0
    out = np.zeros((len(nights), 3))
    for sgn in (-1, 1):
        m = (dts * sgn) >= 0
        if not m.any(): continue
        te = np.sort(np.abs(dts[m]))
        s = solve_ivp(lambda tt, y: np.r_[y[3:], -GM * y[:3] / np.linalg.norm(y[:3]) ** 3], (0, te[-1] + 1e-6),
                      np.r_[y0[:3], sgn * y0[3:]], t_eval=te, rtol=1e-9, atol=1e-11)
        idx = np.where(m)[0][np.argsort(np.abs(dts[m]))]
        out[idx] = s.y[:3].T
    g = out - E; g /= np.linalg.norm(g, axis=1)[:, None]
    pos.append(np.c_[np.degrees(np.arctan2(g[:, 1], g[:, 0])) % 360, np.degrees(np.arcsin(g[:, 2]))])
pos = np.array(pos)  # (n_orbits, n_nights, 2)
med = np.median(pos, axis=0)
cosd = np.cos(np.radians(med[:, 1]))
spread_ra = (np.percentile(pos[:, :, 0], 97.5, axis=0) - np.percentile(pos[:, :, 0], 2.5, axis=0)) * cosd
spread_de = np.percentile(pos[:, :, 1], 97.5, axis=0) - np.percentile(pos[:, :, 1], 2.5, axis=0)
S = requests.Session(); rows = []
for k, m in enumerate(nights):
    jd = m + 2400000.5
    q = (f"https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci?POS={med[k,0]:.5f},{med[k,1]:.5f}"
         f"&WHERE=obsjd>{jd-0.5:.3f}+AND+obsjd<{jd+0.5:.3f}+AND+filtercode=%27zr%27&ct=csv")
    d = None
    for att in range(5):
        try:
            d = pd.read_csv(io.StringIO(S.get(q, timeout=90).text))
            if "infobits" in d.columns:
                break
        except Exception:
            pass
        d = None; time.sleep(10 * (att + 1))
    if d is None:
        print(f"  night MJD {m:.1f}: IRSA query failed after retries; skipped", flush=True); continue
    if len(d):
        d = d[(d.infobits == 0) & (d.seeing <= 4) & (d.maglimit >= 19.0)]
        for _, f in d.iterrows():
            rows.append(dict(mjd=f.obsjd - 2400000.5, dk=m - a.mjd0, ra=med[k, 0], dec=med[k, 1], spread_ra=spread_ra[k],
                             spread_dec=spread_de[k], field=f.field, ccdid=f.ccdid, qid=f.qid, lim=f.maglimit, seeing=f.seeing))
f = pd.DataFrame(rows)
f = f[np.abs(f.dk) > 0.6]  # drop the discovery night itself
f["snr1"] = 5 * 10 ** (-0.4 * (a.mag - f.lim))
f.to_csv(a.out + "_frames.csv", index=False)
pd.DataFrame(dict(mjd=nights, ra=med[:, 0], dec=med[:, 1], spread_ra=spread_ra, spread_dec=spread_de)).to_csv(a.out + "_track.csv", index=False)
print(f"{len(f)} usable zr frames on {f.dk.round().nunique()} nights between {a.start} and {a.end} (discovery night excluded)")
for lo, hi in [(0, 15), (15, 45), (45, 90), (90, 400)]:
    s = f[(f.dk.abs() >= lo) & (f.dk.abs() < hi)]
    if len(s) == 0: print(f"  |dt| {lo:3d}-{hi:3d} d: no frames"); continue
    print(f"  |dt| {lo:3d}-{hi:3d} d: {len(s):3d} frames, median limit {s.lim.median():.2f}, per-frame SNR ~{s.snr1.median():.2f}, "
          f"stacked SNR if perfectly aligned {np.sqrt((s.snr1**2).sum()):.1f}; position spread 95% "
          f"{s.spread_ra.median()*60:.0f}' x {s.spread_dec.median()*60:.0f}'")
print(f"ALL: stacked SNR if perfectly aligned = {np.sqrt((f.snr1**2).sum()):.1f} from {len(f)} frames")
