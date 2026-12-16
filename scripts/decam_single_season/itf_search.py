"""Search the MPC Isolated Tracklet File (80-column obs) for unlinked detections of one-night candidates.

1. Stream the ITF; keep CCD-type observations in a sky box and date range.
2. Group into tracklets (designation + observatory + night); fit a linear rate; keep slow tracklets.
3. For each candidate, propagate its prograde orbit family (orbit_mc.csv state vectors, heliocentric ICRS,
   two-body, light-time ignored, as in one_night_orbits.py) to each tracklet's mean time and report the closest
   orbit in position and the rate difference.

Usage: python itf_search.py --itf itf.txt.gz --cand NAME:orbit_mc.csv:MJD0[,...] --box RA0,RA1,DEC0,DEC1
       --start 2023-08-01 --end 2026-12-31 --max-rate 15 --out PREFIX
"""
import argparse, gzip, numpy as np, pandas as pd
from astropy.time import Time
from astropy.coordinates import get_body_barycentric
import astropy.units as u
from scipy.integrate import solve_ivp
GM = 2.9591220828559115e-4
ap = argparse.ArgumentParser()
ap.add_argument("--itf", required=True); ap.add_argument("--cand", required=True); ap.add_argument("--box", required=True)
ap.add_argument("--start", required=True); ap.add_argument("--end", required=True)
ap.add_argument("--max-rate", type=float, default=15.0, help="arcsec/hour"); ap.add_argument("--out", required=True)
a = ap.parse_args()
ra0, ra1, de0, de1 = map(float, a.box.split(",")); y0s, y1s = a.start[:4], a.end[:4]
mjd_lo, mjd_hi = Time(a.start).mjd, Time(a.end).mjd

rows = []; n_all = 0
with gzip.open(a.itf, "rt", errors="replace") as fh:
    for L in fh:
        n_all += 1
        if len(L) < 80 or L[14] in "sSrRvVxX" or not (y0s <= L[15:19] <= y1s): continue
        try:
            yy, mm, dd = int(L[15:19]), int(L[20:22]), float(L[23:32])
            h, m_, s = float(L[32:34]), float(L[35:37]), float(L[38:44]); ra = 15 * (h + m_ / 60 + s / 3600)
            sg = -1 if L[44] == "-" else 1; d_, dm, ds = float(L[45:47]), float(L[48:50]), float(L[51:56])
            dec = sg * (d_ + dm / 60 + ds / 3600)
        except ValueError:
            continue
        if not (ra0 <= ra <= ra1 and de0 <= dec <= de1): continue
        mjd = Time(f"{yy:04d}-{mm:02d}-{int(dd):02d}").mjd + dd % 1
        if not (mjd_lo <= mjd <= mjd_hi): continue
        mag = L[65:70].strip(); rows.append(dict(id=L[0:12].strip(), code=L[77:80], mjd=mjd, ra=ra, dec=dec,
                                               mag=float(mag) if mag else np.nan, band=L[70]))
o = pd.DataFrame(rows)
print(f"ITF lines {n_all}; observations in box and dates: {len(o)}")
o["night"] = np.floor(o.mjd - 0.3).astype(int)  # crude night boundary, fine for grouping
tr = []
for (i, c, n), g in o.groupby(["id", "code", "night"]):
    if len(g) < 2 or (g.mjd.max() - g.mjd.min()) < 0.005: continue
    t = (g.mjd.values - g.mjd.mean()) * 24; cd = np.cos(np.radians(g.dec.mean()))
    vra = np.polyfit(t, (g.ra.values - g.ra.mean()) * cd * 3600, 1)[0]; vde = np.polyfit(t, (g.dec.values - g.dec.mean()) * 3600, 1)[0]
    tr.append(dict(id=i, code=c, n=len(g), mjd=g.mjd.mean(), ra=g.ra.mean(), dec=g.dec.mean(), span_h=t.max() - t.min(),
                   vra_h=vra, vdec_h=vde, rate_h=np.hypot(vra, vde), mag=g.mag.median(), band=g.band.iloc[0]))
tr = pd.DataFrame(tr)
print(f"tracklets (>=2 obs, >=7 min): {len(tr)}; with rate < {a.max_rate}\"/h: {(tr.rate_h < a.max_rate).sum()}")
slow = tr[tr.rate_h < a.max_rate].reset_index(drop=True)
slow.to_csv(a.out + "_slow_tracklets.csv", index=False)

def earth(mjd):
    tt = Time(mjd, format="mjd")
    return np.array([(get_body_barycentric("earth", x) - get_body_barycentric("sun", x)).xyz.to(u.AU).value for x in tt])

res = []
for spec in a.cand.split(","):
    name, path, mjd0 = spec.rsplit(":", 2); mjd0 = float(mjd0)
    mc = pd.read_csv(path)
    hvec = np.cross(mc[["rx", "ry", "rz"]].values, mc[["vx", "vy", "vz"]].values)
    hn = hvec / np.linalg.norm(hvec, axis=1)[:, None]
    inc = np.degrees(np.arccos(np.clip(hn[:, 2] * 0.9174820621 - hn[:, 1] * 0.3977771559, -1, 1)))
    mc = mc[inc < 90].reset_index(drop=True)
    times = np.unique(np.r_[slow.mjd.values, slow.mjd.values + 1 / 24])
    E = earth(times)
    sky = np.zeros((len(mc), len(times), 2))
    for k, r in mc.iterrows():
        y0 = np.array([r.rx, r.ry, r.rz, r.vx, r.vy, r.vz]); dts = times - mjd0; P = np.zeros((len(times), 3))
        for sgn in (-1, 1):
            m = (dts * sgn) >= 0
            if not m.any(): continue
            order = np.argsort(np.abs(dts[m])); te = np.abs(dts[m])[order]
            s = solve_ivp(lambda tt, y: np.r_[y[3:], -GM * y[:3] / np.linalg.norm(y[:3]) ** 3], (0, te[-1] + 1e-6),
                          np.r_[y0[:3], sgn * y0[3:]], t_eval=te, rtol=1e-9, atol=1e-11)
            P[np.where(m)[0][order]] = s.y[:3].T
        g = P - E; g /= np.linalg.norm(g, axis=1)[:, None]
        sky[k, :, 0] = np.degrees(np.arctan2(g[:, 1], g[:, 0])) % 360; sky[k, :, 1] = np.degrees(np.arcsin(g[:, 2]))
    for j, t in slow.iterrows():
        k0 = np.searchsorted(times, t.mjd); k1 = np.searchsorted(times, t.mjd + 1 / 24)
        cd = np.cos(np.radians(t.dec))
        sep = np.hypot((sky[:, k0, 0] - t.ra) * cd, sky[:, k0, 1] - t.dec) * 3600
        pv = np.c_[(sky[:, k1, 0] - sky[:, k0, 0]) * cd, sky[:, k1, 1] - sky[:, k0, 1]] * 3600  # arcsec/hour
        dv = np.hypot(pv[:, 0] - t.vra_h, pv[:, 1] - t.vdec_h)
        cloud = np.c_[(sky[:, k0, 0] - np.median(sky[:, k0, 0])) * cd, sky[:, k0, 1] - np.median(sky[:, k0, 1])] * 3600
        sig = np.percentile(np.hypot(*cloud.T), 95)
        best = np.argmin(sep + 3600 * 0 * dv)
        res.append(dict(cand=name, **t.to_dict(), dt_days=t.mjd - mjd0, min_sep_arcsec=sep.min(), cloud95_arcsec=sig,
                        n_orbits_within_60=(sep < 60).sum(), n_orbits_within_60_and_rate_1=((sep < 60) & (dv < 1.0)).sum(),
                        dv_best=dv[sep.argmin()], pred_rate_h=np.hypot(*pv[sep.argmin()])))
R = pd.DataFrame(res); R.to_csv(a.out + "_matches.csv", index=False)
for name, g in R.groupby("cand"):
    in_cloud = g[g.min_sep_arcsec < np.maximum(60, 0.0)]
    print(f"\n{name}: {len(g)} slow tracklets tested; inside its orbit cloud (some orbit within 60\"): {len(in_cloud)}; "
          f"of those with matching rate (<1\"/h): {(g.n_orbits_within_60_and_rate_1 > 0).sum()}")
    print(g.sort_values("min_sep_arcsec").head(8)[["id", "code", "mjd", "dt_days", "ra", "dec", "mag", "band", "rate_h",
          "pred_rate_h", "min_sep_arcsec", "cloud95_arcsec", "dv_best", "n_orbits_within_60_and_rate_1"]].round(2).to_string(index=False))
