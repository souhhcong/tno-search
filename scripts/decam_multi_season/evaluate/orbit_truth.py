"""Two-body orbits integrated directly, to test the faster position formulas against. Shares no code with them."""
import numpy as np
from astropy import constants as C, units as u
from astropy.coordinates import EarthLocation, get_body_barycentric, get_body_barycentric_posvel
from astropy.time import Time

ARC = u.rad.to(u.arcsec)
MU = C.GM_sun.to_value(u.au**3/u.day**2)
CL = C.c.to_value(u.au/u.day)
SITE = EarthLocation.from_geodetic(-70.80653*u.deg, -30.16967*u.deg, 2215*u.m)


def basis(point):
    a, d = np.radians(point)
    return np.array(
        [
            [-np.sin(a), np.cos(a), 0],
            [-np.cos(a) * np.sin(d), -np.sin(a) * np.sin(d), np.cos(d)],
            [np.cos(a) * np.cos(d), np.sin(a) * np.cos(d), np.sin(d)],
        ]
    )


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


def draw(rng, point, ref):
    d = np.exp(rng.uniform(np.log(250), np.log(2000)))
    b = basis(point); a = rng.uniform(-300, 300, 2)/ARC
    line = np.r_[a, 1]@b; line /= np.linalg.norm(line)
    obs, _ = site(np.array([ref])); r = obs[0] + d*line
    v = rng.normal(size=3); v *= np.sqrt(2*MU/d)*rng.uniform()**(1/3)*.999/np.linalg.norm(v)
    return d, r, v
