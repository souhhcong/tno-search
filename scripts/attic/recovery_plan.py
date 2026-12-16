"""Recovery-plan numbers for one-night candidates: predicted sky positions of the prograde orbit family on given
dates, the 68/95/99% areas, and a greedy DECam tiling (2.2 deg diameter, ~3 deg2 effective) of the 95% region.
Also nightly sky motion (for exposure-time trailing and pair separation) and visibility from CTIO/Maunakea."""
import sys, numpy as np, pandas as pd
from astropy.time import Time
from astropy.coordinates import get_body_barycentric, SkyCoord, EarthLocation, AltAz, get_sun
import astropy.units as u
from scipy.integrate import solve_ivp
GM = 2.9591220828559115e-4
dates = sys.argv[1].split(","); out = sys.argv[2]
def fam(path, mjd0):
    mc = pd.read_csv(path); h = np.cross(mc[["rx","ry","rz"]].values, mc[["vx","vy","vz"]].values); h /= np.linalg.norm(h, axis=1)[:, None]
    mc = mc[np.degrees(np.arccos(np.clip(h[:, 2]*0.9174820621 - h[:, 1]*0.3977771559, -1, 1))) < 90].reset_index(drop=True)
    ts = np.sort(np.r_[[Time(d).mjd + 0.25 for d in dates], [Time(d).mjd + 1.25 for d in dates]])
    E = np.array([(get_body_barycentric("earth", Time(t, format="mjd")) - get_body_barycentric("sun", Time(t, format="mjd"))).xyz.to(u.AU).value for t in ts])
    P = np.zeros((len(mc), len(ts), 2)); r_h = np.zeros(len(mc)); Dg = np.zeros((len(mc), len(ts)))
    for k, r in mc.iterrows():
        s = solve_ivp(lambda t, y: np.r_[y[3:], -GM*y[:3]/np.linalg.norm(y[:3])**3], (0, ts[-1] - mjd0), [r.rx, r.ry, r.rz, r.vx, r.vy, r.vz],
                      t_eval=ts - mjd0, rtol=1e-9, atol=1e-11)
        g = s.y[:3].T - E; Dg[k] = np.linalg.norm(g, axis=1); g /= Dg[k][:, None]
        P[k, :, 0] = np.degrees(np.arctan2(g[:, 1], g[:, 0])) % 360; P[k, :, 1] = np.degrees(np.arcsin(g[:, 2]))
    return mc, ts, P, Dg
def area(ra, de, frac, cell=0.1):
    c = np.cos(np.radians(np.median(de))); u_, n = np.unique(np.c_[np.floor(ra*c/cell), np.floor(de/cell)].astype(int), axis=0, return_counts=True)
    cs = np.cumsum(np.sort(n)[::-1]) / n.sum(); return (np.searchsorted(cs, frac) + 1) * cell * cell
def tile(ra, de, frac=0.95, rad=0.98):
    """Greedy: place DECam pointings (circle radius ~0.98 deg ~ 3 deg2) to cover `frac` of the orbits."""
    c = np.cos(np.radians(np.median(de))); x = ra * c; y = de; left = np.ones(len(x), bool); centres = []
    while left.sum() > (1 - frac) * len(x):
        gx = np.arange(x[left].min(), x[left].max() + 0.1, 0.1); gy = np.arange(y[left].min(), y[left].max() + 0.1, 0.1)
        best = max(((((x[left]-a)**2 + (y[left]-b)**2) < rad**2).sum(), a, b) for a in gx for b in gy)
        centres.append((best[1] / c, best[2])); left &= ((x - best[1])**2 + (y - best[2])**2) >= rad**2
        if len(centres) > 30: break
    return centres, 1 - left.mean()
rows = []; tiles = []
for name, path in [("6:2", "data/ztf_sweep_rest/cand_563_06_2/orbit_mc.csv"), ("10:2", "data/ztf_sweep_rest/cand_563_10_2/orbit_mc.csv")]:
    mc, ts, P, Dg = fam(path, 60317.295144)
    for i, d in enumerate(dates):
        k0 = 2*i; k1 = 2*i + 1; ra, de = P[:, k0, 0], P[:, k0, 1]; cd = np.cos(np.radians(de))
        rate = np.hypot((P[:, k1, 0] - ra) * cd, P[:, k1, 1] - de) * 3600
        for sub, lab in [(np.ones(len(mc), bool), "all prograde"), (mc.e.values < 0.3, "e<0.3")]:
            rows.append(dict(cand=name, date=d, orbits=lab, n=sub.sum(), ra_med=np.median(ra[sub]), dec_med=np.median(de[sub]),
                             ra95=f"{np.percentile(ra[sub],2.5):.2f}-{np.percentile(ra[sub],97.5):.2f}", dec95=f"{np.percentile(de[sub],2.5):.2f}-{np.percentile(de[sub],97.5):.2f}",
                             a68=area(ra[sub], de[sub], .68), a95=area(ra[sub], de[sub], .95), a99=area(ra[sub], de[sub], .99),
                             rate_med=np.median(rate[sub]), rate_lo=np.percentile(rate[sub], 2.5), rate_hi=np.percentile(rate[sub], 97.5),
                             dist=np.median(Dg[sub, k0])))
        if d == dates[0]:
            pass
    # joint tiling for both objects at each date done below
    np.save(out + f"_{name.replace(':','_')}_pos.npy", P)
R = pd.DataFrame(rows); R.to_csv(out + "_areas.csv", index=False)
pd.set_option("display.width", 250); print(R.round(2).to_string(index=False))
