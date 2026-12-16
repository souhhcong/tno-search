import gzip, sys, numpy as np, pandas as pd
from astropy.time import Time
from astropy.coordinates import get_body_barycentric
import astropy.units as u
from scipy.integrate import solve_ivp
from scipy.spatial import cKDTree
GM = 2.9591220828559115e-4
obs = []
for L in gzip.open(sys.argv[1], "rt", errors="replace"):
    if L[77:80] == "T09" and L[15:22] in ("2024 12", "2024 11"):
        ra = 15 * (float(L[32:34]) + float(L[35:37]) / 60 + float(L[38:44]) / 3600)
        de = (-1 if L[44] == "-" else 1) * (float(L[45:47]) + float(L[48:50]) / 60 + float(L[51:56]) / 3600)
        mjd = Time(f"{L[15:19]}-{L[20:22]}-{L[23:25]}").mjd + float(L[23:32]) % 1
        mag = L[65:70].strip()
        obs.append((mjd, ra, de, float(mag) if mag else np.nan, L[0:12].strip()))
o = pd.DataFrame(obs, columns=["mjd", "ra", "dec", "mag", "id"]); o["night"] = np.floor(o.mjd - 0.3).astype(int)
print(f"T09 (Subaru HSC) ITF detections, Nov-Dec 2024, whole sky: {len(o)}")
for n, g in o.groupby("night"):
    print(f"  {Time(n, format='mjd').iso[:10]}: {len(g)} obs, RA {g.ra.min():.2f}-{g.ra.max():.2f}, Dec {g.dec.min():.2f}-{g.dec.max():.2f}, "
          f"mag median {g.mag.median():.2f}, 95% {g.mag.quantile(.95):.2f}")
sel = o[(o.ra > 80) & (o.ra < 115) & (o.dec > 10) & (o.dec < 30)]
for name, path in [("10:2", "data/attic/ztf_sweep_rest/cand_563_10_2/orbit_mc.csv"), ("6:2", "data/attic/ztf_sweep_rest/cand_563_06_2/orbit_mc.csv")]:
    mc = pd.read_csv(path); h = np.cross(mc[["rx","ry","rz"]].values, mc[["vx","vy","vz"]].values); h /= np.linalg.norm(h, axis=1)[:, None]
    mc = mc[np.degrees(np.arccos(np.clip(h[:, 2]*0.9174820621 - h[:, 1]*0.3977771559, -1, 1))) < 90]
    print(f"\n{name}: {len(mc)} prograde orbits")
    for n, g in sel.groupby("night"):
        t = g.mjd.median(); tt = Time(t, format="mjd")
        E = (get_body_barycentric("earth", tt) - get_body_barycentric("sun", tt)).xyz.to(u.AU).value
        P = []
        for _, r in mc.iterrows():
            s = solve_ivp(lambda x, y: np.r_[y[3:], -GM*y[:3]/np.linalg.norm(y[:3])**3], (0, t - 60317.295144),
                          [r.rx, r.ry, r.rz, r.vx, r.vy, r.vz], rtol=1e-9, atol=1e-11)
            v = s.y[:3, -1] - E; v /= np.linalg.norm(v); P.append((np.degrees(np.arctan2(v[1], v[0])) % 360, np.degrees(np.arcsin(v[2]))))
        P = np.array(P); cd = np.cos(np.radians(19))
        d, _ = cKDTree(np.c_[g.ra * cd, g.dec]).query(np.c_[P[:, 0] * cd, P[:, 1]])
        print(f"  {Time(n, format='mjd').iso[:10]} (Subaru detections in area: {len(g)}, Dec {g.dec.min():.2f}-{g.dec.max():.2f}): "
              f"orbits at RA {np.percentile(P[:,0],2.5):.2f}-{np.percentile(P[:,0],97.5):.2f} (full {P[:,0].min():.2f}-{P[:,0].max():.2f}), "
              f"Dec {np.percentile(P[:,1],2.5):.2f}-{np.percentile(P[:,1],97.5):.2f} (full {P[:,1].min():.2f}-{P[:,1].max():.2f}); "
              f"nearest Subaru detection to any orbit {d.min():.2f} deg (median {np.median(d):.2f}); "
              f"orbits within 0.75 deg of a detection: {(d < 0.75).mean()*100:.1f}%, within 0.5 deg: {(d < 0.5).mean()*100:.1f}%")
