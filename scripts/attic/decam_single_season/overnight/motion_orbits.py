"""How close do predicted 2015/2017 positions come to true ones? Truth does not use the search's path formula."""
import sys, json, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
codepaths.add()
from astropy import units as u, constants as C
from astropy.coordinates import EarthLocation, get_body_barycentric, get_body_barycentric_posvel
from astropy.time import Time
from scipy.optimize import least_squares
import requests
from v9_motion import Projection, ARC, ESCAPE, basis
from v9_link import alternatives
MU = C.GM_sun.to_value(u.au**3/u.day**2); CL = C.c.to_value(u.au/u.day)
SITE = EarthLocation.from_geodetic(-70.80653*u.deg, -30.16967*u.deg, 2215*u.m)
CASES = [("x2","t-03+02_1"),("x1","t+02+01_0"),("c3","t+00+00_0"),("c3","t+03-04_1"),("x3","t+05-01_0")]
OUT = Path("data/decam_single_season/prediction_check")

def case(f, n):
    j = json.load(open(f"data/decam_single_season/overnight/seasons/{f}_{n}/adjacent_results.json"))[0]
    with np.load(f"data/decam_single_season/overnight/seasons/{f}_{n}/{n}/adjacent/nightly.npz") as z: s = z["mjd"]
    return j["point"], j["ref"], np.array(j["times"]), s

def site(t):
    T = Time(t, format="mjd", scale="utc")
    T.delta_ut1_utc = 0
    g = SITE.get_gcrs_posvel(T)[0].xyz.to_value(u.au).T
    return get_body_barycentric("earth", T).xyz.to_value(u.au).T + g, T

def truth(r0, v0, ref, t):
    """Two-body path about the Sun by direct integration, light time, observed from the telescope (ICRF, astrometric)."""
    from scipy.integrate import solve_ivp
    obs, T = site(t)
    S = Time(ref, format="mjd")
    sun, sv = get_body_barycentric_posvel("sun", S)
    sun, sv = sun.xyz.to_value(u.au), sv.xyz.to_value(u.au/u.day)
    rhs = lambda _, y: np.r_[y[3:], -MU*y[:3]/np.linalg.norm(y[:3])**3]
    dt = np.asarray(t) - ref; y0 = np.r_[r0 - sun, v0 - sv]
    sols = [solve_ivp(rhs, (0, e), y0, dense_output=True, rtol=1e-12, atol=1e-13) for e in (dt.min() - 25, dt.max() + 5)]
    pos = lambda x, w: sols[0 if x < 0 else 1].sol(x)[:3] + w
    out = []
    for k, d in enumerate(dt):
        w = get_body_barycentric("sun", Time(t[k], format="mjd")).xyz.to_value(u.au)
        tau = 0
        for _ in range(4):
            p = pos(d - tau, w) - obs[k]; tau = np.linalg.norm(p)/CL
        out.append(p/np.linalg.norm(p))
    return np.array(out)

def plane(m, dirs):
    ra, dec = np.degrees(np.arctan2(dirs[:,1], dirs[:,0])) % 360, np.degrees(np.arcsin(dirs[:,2]))
    return np.array(m.w.world_to_pixel_values(ra, dec)).T

def draw(rng, point, ref):
    d = np.exp(rng.uniform(np.log(250), np.log(2000)))
    b = basis(point); a = rng.uniform(-300, 300, 2)/ARC
    line = np.r_[a, 1]@b; line /= np.linalg.norm(line)
    obs, _ = site(np.array([ref])); r = obs[0] + d*line
    v = rng.normal(size=3); v *= np.sqrt(2*MU/d)*rng.uniform()**(1/3)*.999/np.linalg.norm(v)
    return d, r, v

def fitq(m, xy, q0, w=None):
    x0 = np.r_[q0[:2], q0[2:4], q0[4]]
    sc = np.array([1, 1, .01, .01, 1e-4])
    f = lambda x: (m.track(x*sc) - xy).ravel()
    lo = np.r_[-np.inf, -np.inf, -1.5, -1.5, 1/2000]/sc; hi = np.r_[np.inf, np.inf, 1.5, 1.5, 1/250]/sc
    r = least_squares(f, np.clip(x0/sc, lo+1e-9, hi-1e-9), bounds=(lo, hi), x_scale="jac")
    return r.x*sc

if __name__ == "__main__":
    rng = np.random.default_rng(20261213)
    SIG = 1.2/2.355
    n = int(sys.argv[1]); rows = []
    for f, name in CASES:
        point, ref, td, ts = case(f, name)
        md, ms = Projection(td, ref, point), Projection(ts, ref, point)
        m0 = Projection(np.r_[td, ts], ref, point)
        for _ in range(n):
            d, r, v = draw(rng, point, ref)
            xy = plane(md, truth(r, v, ref, np.r_[td, ts])); xd, xs = xy[:len(td)], xy[len(td):]
            b = basis(point); vt = (b@v)[:2]*ARC/d
            q0 = np.r_[plane(md, truth(r, v, ref, np.array([ref-.001, ref+.001])))[0], vt, 1/d]
            full = fitq(m0, xy, q0)
            shape = np.linalg.norm(m0.track(full) - xy, axis=1).max()
            perfect = np.linalg.norm(ms.track(q0) - xs, axis=1).max()
            q = fitq(md, xd + rng.normal(0, .2, xd.shape), q0)
            q[2:4] *= min(1, ESCAPE*q[4]**1.5/max(1e-30, np.linalg.norm(q[2:4])))
            single = np.linalg.norm(ms.track(q) - xs, axis=1)
            trial = alternatives(md, q)
            best = np.inf; keep = 0
            if len(trial):
                rot = ms.rotation(q); h = ms.delta*trial[:,None,4:5] + ms.dt*(trial[:,2:4]@rot[:2])[:,None,:]
                p = (rot[2,2]*trial[:,None,:2] + h[:,:,:2])/(rot[2,2] + h[:,:,2:]/ARC)
                e = np.linalg.norm(p - xs, axis=2); resp = np.exp(-e**2/(4*SIG**2)).mean(1)
                i = resp.argmax(); best = np.sqrt((e[i]**2).mean()); keep = resp[i]
            rows.append(dict(case=f"{f} {name}", d=d, v=float(np.hypot(*vt)), shape=shape, perfect=perfect, single=float(np.median(single)),
                             best=float(best), keep=float(keep), dfit=1/q[4], ntrial=len(trial)))
    (OUT/"orbits.json").write_text(json.dumps(rows))
    A = lambda k, s=rows: np.array([r[k] for r in s])
    pr = lambda x: "median %.3f  90%% %.3f  max %.3f" % (np.median(x), np.percentile(x, 90), x.max())
    print("formula shape error, best fit to all nights  ", pr(A("shape")))
    print("formula error with exact 2016 position/speed ", pr(A("perfect")))
    print("single 2016 prediction, 0.2 arcsec noise     ", pr(A("single")))
    print("nearest of the tried paths, rms              ", pr(A("best")))
    k = A("keep"); print("signal kept: median %.3f 10%% %.3f min %.3f, kept>0.9: %.3f, >0.8: %.3f" % (np.median(k), np.percentile(k,10), k.min(), (k>.9).mean(), (k>.8).mean()))
    for c in sorted({r["case"] for r in rows}):
        s = [r for r in rows if r["case"] == c]; print(c, "single %.1f best %.2f keep10%% %.2f" % (np.median(A("single", s)), np.median(A("best", s)), np.percentile(A("keep", s), 10)))
    for lo, hi in ((250,400),(400,800),(800,2000)):
        s = [r for r in rows if lo <= r["d"] < hi]; print(lo, hi, len(s), "shape %.3f single %.1f best90 %.2f keep10 %.2f kept>.9 %.2f" % (A("shape",s).max(), np.median(A("single",s)), np.percentile(A("best",s),90), np.percentile(A("keep",s),10), (A("keep",s)>.9).mean()))
