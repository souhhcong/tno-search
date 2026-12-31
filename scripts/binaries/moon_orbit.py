"""Refit the orbit of Makemake's moon from published positions (docs/makemake-moon.md).

    .venv/bin/python -B scripts/binaries/moon_orbit.py

Searches all periods and tilts, fits circular and eccentric orbits, predicts the 2025-26 positions from the 2018-19 ones,
and finds when the bodies can cross or shadow each other. Positions: docs/makemake-moon-positions.csv.
"""

from __future__ import annotations

import contextlib
import csv
import io
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.binaries.orbit_math import ARCSEC, AU, GRAVITY, anomaly, sky_axes  # noqa: E402

POSITIONS = ROOT/"docs/makemake-moon-positions.csv"
LIGHT = 173.144632674                        # au per day
REFERENCE = 58500.                           # MJD at Makemake
MAS = ARCSEC/1000
PERIODS = (5., 100.)                         # days searched
STEPS = [1e-3, 100, .01, .01, .01, .01, .01]
RADIUS, RADIUS_ERROR = 715., 15.             # km, Makemake
MOON_RADIUS = 125.                           # km, the largest published estimate


@dataclass(frozen=True)
class Positions:
    names: tuple[str, ...]
    days: np.ndarray                         # when the light left Makemake, since REFERENCE
    axes: np.ndarray                         # east and north unit vectors
    km: np.ndarray                           # offsets of the moon
    error: np.ndarray                        # km
    scale: np.ndarray                        # km per mas

    def only(self, keep):
        k = np.array([bool(keep(n)) for n in self.names])
        return Positions(tuple(np.array(self.names)[k]), self.days[k], self.axes[k], self.km[k], self.error[k], self.scale[k])


def horizons(**fields):
    fields = {"format": "text", "COMMAND": "'136472;'", "OBJ_DATA": "'NO'", "CSV_FORMAT": "'YES'", **fields}
    text = subprocess.run(["curl", "-s", "-m", "90", "-G", "https://ssd.jpl.nasa.gov/api/horizons.api",
                           *(x for k, v in fields.items() for x in ("--data-urlencode", f"{k}={v}"))], capture_output=True, text=True, check=True).stdout
    if "$$SOE" not in text:
        raise RuntimeError(text[-800:])
    return [line.split(",") for line in text.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()]


def read_positions(source):
    """One person's measurements, with directions and distances as seen from Hubble."""
    with POSITIONS.open() as f:
        rows = sorted((r for r in csv.DictReader(f) if r["source"] == source), key=lambda r: float(r["mjd"]))
    mjd = np.array([float(r["mjd"]) for r in rows])
    sky = horizons(EPHEM_TYPE="'OBSERVER'", CENTER="'500@-48'", TLIST=",".join(f"'{t+2400000.5:.6f}'" for t in mjd), TIME_TYPE="'UT'", QUANTITIES="'1,20'",
                   ANG_FORMAT="'DEG'", EXTRA_PREC="'YES'", CAL_FORMAT="'JD'")
    ra, dec, far = np.array([[float(x) for x in r[3:6]] for r in sky]).T
    scale = far*AU*MAS
    value = lambda key: np.array([float(r[key]) for r in rows])
    return Positions(tuple(r["visit"] for r in rows), mjd-far/LIGHT-REFERENCE, np.array([sky_axes(a, d) for a, d in zip(ra, dec)]),
                     np.stack([value("east_mas"), value("north_mas")], 1)*scale[:, None], value("error_mas")*scale, scale)


def pole_vector(ra, dec):
    return np.stack([np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)], -1)


def orbit_plane(ra, dec):
    """Two unit vectors in the orbit plane; the moon moves from the first to the second."""
    first = np.stack([-np.sin(ra), np.cos(ra), 0*ra], -1)
    return first, np.cross(pole_vector(ra, dec), first)


def track(q, days):
    """Kepler orbit in km. q: period, size, pole RA, pole Dec, mean longitude at REFERENCE, e cos w, e sin w."""
    period, size, ra, dec, longitude, k, h = q
    ecc, w = np.hypot(k, h), np.arctan2(h, k)
    e = anomaly(longitude+2*np.pi*np.asarray(days)/period-w, ecc)
    x, y = size*(np.cos(e)-ecc), size*np.sqrt(1-ecc**2)*np.sin(e)
    first, second = orbit_plane(np.float64(ra), np.float64(dec))
    return np.outer(x*np.cos(w)-y*np.sin(w), first)+np.outer(x*np.sin(w)+y*np.cos(w), second)


def misses(q, seen):
    return (np.einsum("nij,nj->ni", seen.axes, track(q, seen.days))-seen.km)/seen.error[:, None]


def fit(q, seen, circular):
    free = 5 if circular else 7
    full = lambda p: np.concatenate([p, np.zeros(7-free)])
    limits = ([1, 100, -np.inf, -np.inf, -np.inf, -.65, -.65][:free], [1000, 1e6, np.inf, np.inf, np.inf, .65, .65][:free])
    out = least_squares(lambda p: misses(full(p), seen).ravel(), np.asarray(q)[:free], x_scale=STEPS[:free], bounds=limits, max_nfev=400)
    return 2*out.cost, full(out.x), np.linalg.pinv(out.jac.T@out.jac)


def tidy(q):
    ra, dec = q[2], np.arctan2(np.sin(q[3]), np.cos(q[3]))
    pole = pole_vector(ra, dec)
    return np.degrees(np.arctan2(pole[1], pole[0])) % 360, np.degrees(np.arcsin(pole[2]))


def all_poles(count=2500):
    k = np.arange(count)+.5
    return (np.pi*(1+5**.5)*k) % (2*np.pi), np.arcsin(1-2*k/count)


def circular_search(seen, periods=PERIODS, extra=40., keep=60):
    """Circular orbits over every period and pole. With both held, the size and phase are a linear fit. extra: mas added for the grid's coarseness."""
    ra, dec = all_poles()
    first, second = orbit_plane(ra, dec)
    u, v = (np.einsum("nij,pj->pni", seen.axes, a) for a in (first, second))
    weight = 1/np.hypot(seen.error, extra*seen.scale)[None, :, None]
    y = seen.km[None]*weight
    rates = np.arange(1/periods[1], 1/periods[0], .04/np.ptp(seen.days))
    best = []
    for rate in rates:
        c, s = (f(2*np.pi*rate*seen.days)[None, :, None] for f in (np.cos, np.sin))
        a, b = (u*c+v*s)*weight, (v*c-u*s)*weight
        aa, bb, ab, ay, by = (a*a).sum((1, 2)), (b*b).sum((1, 2)), (a*b).sum((1, 2)), (a*y).sum((1, 2)), (b*y).sum((1, 2))
        det = aa*bb-ab**2
        p, r = (bb*ay-ab*by)/det, (aa*by-ab*ay)/det
        chi2 = (y**2).sum()-p*ay-r*by
        for j in np.argsort(chi2)[:4]:
            best.append((chi2[j], [1/rate, np.hypot(p[j], r[j]), ra[j], dec[j], np.arctan2(r[j], p[j]), 0, 0]))
    best.sort(key=lambda o: o[0])
    return distinct(sorted((fit(q, seen, True) for _, q in best[:keep*8]), key=lambda o: o[0]))[:keep]


def distinct(orbits):
    out = []
    for o in orbits:
        same = lambda x: abs(o[1][0]/x[1][0]-1) < 3e-4 and pole_vector(*o[1][2:4])@pole_vector(*x[1][2:4]) > .98
        if not any(map(same, out)):
            out.append(o)
    return out


def eccentric_search(seen, periods=PERIODS, extra=40., limit=60.):
    """Eccentric orbits over every period. With the period, shape and phase held, the two axes of the ellipse are a linear fit.
    They are left free to be skewed, so no true orbit fits better than its grid point, apart from the grid's coarseness."""
    ecc, phase = (a.ravel() for a in np.meshgrid([0, .1, .2, .3, .4, .5, .6], np.arange(48)*2*np.pi/48))
    weight = 1/np.hypot(seen.error, extra*seen.scale)
    y = (seen.km*weight[:, None]).ravel()
    found = []
    for rate in np.arange(1/periods[1], 1/periods[0], .04/np.ptp(seen.days)):
        e = anomaly(2*np.pi*rate*seen.days[None]+phase[:, None], ecc[:, None])
        shape = np.stack([np.cos(e)-ecc[:, None], np.sqrt(1-ecc[:, None]**2)*np.sin(e)], 2)
        design = np.einsum("dnc,nij,n->dnicj", shape, seen.axes, weight).reshape(len(ecc), len(y), 6)
        normal = np.einsum("dyi,dyj->dij", design, design)+np.eye(6)*1e-12
        right = np.einsum("dyi,y->di", design, y)
        axes = np.linalg.solve(normal, right[..., None])[..., 0]
        chi2 = y@y-(axes*right).sum(1)
        for d in np.argsort(chi2)[:2]:
            if chi2[d] < limit:
                found.append((chi2[d], 1/rate, ecc[d], phase[d], axes[d].reshape(2, 3)))
    found.sort(key=lambda o: o[0])
    orbits = []
    for _, period, e, phase0, (p, r) in found[:400]:
        for pole in _poles_of(p, r, seen):
            ra, dec = np.arctan2(pole[1], pole[0]), np.arcsin(np.clip(pole[2], -1, 1))
            first, second = orbit_plane(ra, dec)
            w = np.arctan2(p@second, p@first)
            q = [period, min(max(np.linalg.norm(p), 1000), 1e5), ra, dec, phase0+w, e*np.cos(w), e*np.sin(w)]
            orbits.append(fit(q, seen, False))
    return len(found), distinct(sorted(orbits, key=lambda o: o[0]))


def _poles_of(p, r, seen):
    """The two poles whose tilted ellipse looks like the skewed one on the sky."""
    axes = seen.axes[len(seen.axes)//2]
    sight = np.cross(*axes)
    p2, r2 = axes@p, axes@r
    gap, cross = p2@p2-r2@r2, p2@r2
    depth = np.sqrt(max((-gap+np.sqrt(gap**2+4*cross**2))/2, 100))
    for side in (1, -1):
        pole = np.cross(p2@axes+side*depth*sight, r2@axes-side*cross/depth*sight)
        yield pole/np.linalg.norm(pole)


def mass(q):
    return 4*np.pi**2*q[1]**3/(GRAVITY*(q[0]*86400)**2)


def density(kg, radius=RADIUS):
    return kg/(4/3*np.pi*(radius*1e5)**3)*1000


def describe(orbit):
    chi2, q, cov = orbit
    err = np.sqrt(np.diag(cov))
    ra, dec = tidy(q)
    kg = mass(q)
    slope = np.array([-2/q[0], 3/q[1]])
    kg_error = kg*np.sqrt(slope@cov[:2, :2]@slope)
    return (f"chi2 {chi2:8.2f}  P {q[0]:.5f} ± {err[0]:.5f} d  a {q[1]:.0f} ± {err[1]:.0f} km  pole {ra:.2f} {dec:+.2f}  e {np.hypot(q[5], q[6]):.4f}"
            f"  mass {kg/1e21:.3f} ± {kg_error/1e21:.3f}e21 kg  density {density(kg):.2f}")


def sight_lines(center, start, stop, step):
    """MJD and unit vectors from Makemake's direction as seen from the Sun or Earth."""
    rows = horizons(EPHEM_TYPE="'VECTORS'", CENTER=f"'{center}'", START_TIME=f"'{start}'", STOP_TIME=f"'{stop}'", STEP_SIZE=f"'{step}'",
                    VEC_TABLE="'1'", VEC_CORR="'LT'", REF_PLANE="'FRAME'", OUT_UNITS="'AU-D'")
    at = np.array([[float(x) for x in (r[0], *r[2:5])] for r in rows])
    return at[:, 0]-2400000.5, at[:, 1:]/np.linalg.norm(at[:, 1:], axis=1)[:, None]


def closest(q, sight):
    """Smallest separation the orbit allows, seen along each line of sight, km."""
    return q[1]*(1-np.hypot(q[5], q[6]))*np.abs(sight@pole_vector(*q[2:4]))


def year(mjd):
    return 2000+(mjd-51544.5)/365.25


LATE = ("ifmc01", "ifmc02", "ifmc03", "ifmc04")


def late(name):
    return name in LATE


def used(name):
    """27 April 2015 stays out of the fits, as a check."""
    return name != "icoh03"


def total_miss(q, seen):
    return np.hypot(*(misses(q, seen)*(seen.error/seen.scale)[:, None]).T)


def fit_with_nuisance(q, seen):
    """Circular orbit when the four late positions may share an unknown shift, scale and rotation."""
    group = np.array([late(n) for n in seen.names])

    def shifted(p):
        east, north, size, turn = p[5:]/1000
        km = misses(np.r_[p[:5], 0, 0], seen)*seen.error[:, None]
        change = np.stack([east*1000*seen.scale+size*seen.km[:, 0]-turn*seen.km[:, 1], north*1000*seen.scale+size*seen.km[:, 1]+turn*seen.km[:, 0]], 1)
        return ((km-change*group[:, None])/seen.error[:, None]).ravel()
    out = least_squares(shifted, np.r_[q[:5], 0, 0, 0, 0], x_scale=[*STEPS[:5], 1, 1, 1, 1], max_nfev=400)
    return 2*out.cost, out.x[5:]


def fit_with_drift(q, seen, most):
    """Circular orbit whose pole moves steadily, by at most `most` degrees a year in each direction."""
    years = seen.days/365.25

    def drifting(p):
        at = [np.r_[p[0], p[1], p[2]+p[5]*t, p[3]+p[6]*t, p[4], 0, 0] for t in years]
        km = np.array([seen.axes[k]@track(a, seen.days[k:k+1])[0] for k, a in enumerate(at)])
        return ((km-seen.km)/seen.error[:, None]).ravel()
    limit = np.radians(most)
    out = least_squares(drifting, np.r_[q[:5], 0, 0], x_scale=[*STEPS[:5], .001, .001], bounds=([-np.inf]*5+[-limit]*2, [np.inf]*5+[limit]*2), max_nfev=400)
    return 2*out.cost


def fastest_drift(q, spin_hours):
    """Upper limit on how fast Makemake's flattening can turn the orbit pole, degrees a year. A uniform fluid body is the flattest case."""
    spin = 2*np.pi/(spin_hours*3600)
    j2 = .5*spin**2*RADIUS**3/(GRAVITY*mass(q))
    return j2, 1.5*360/q[0]*365.25*j2*(RADIUS/q[1])**2*.5   # sin i cos i is at most one half


def season(q, sight, when, reach):
    """First and last year of the crossing season around 2013, years."""
    touch = when[(closest(q, sight) < reach) & (when > 1990) & (when < 2040)]
    return (touch[0], touch[-1]) if len(touch) else (np.nan, np.nan)


def print_circular(seen):
    print("GLOBAL CIRCULAR SEARCH, 5 to 100 days, 11 positions of 2018-26")
    found = circular_search(seen)
    print(*("  "+describe(o) for o in found[:6]), sep="\n")
    return found


def print_eccentric(seen):
    tried, found = eccentric_search(seen)
    print(f"GLOBAL ECCENTRIC SEARCH, e up to 0.65, {tried} starts")
    print(*("  "+describe(o) for o in found[:6]), sep="\n")
    return found


def print_prediction(source, early, target, old):
    print(f"FROM {source} 2018-19 ALONE, then predicting 2025-26 and 27 April 2015 (total miss, mas)")
    for o in circular_search(early, (10., 30.))[:4]:
        print(" ", describe(o), " late", total_miss(o[1], target).round(0), " 2015", total_miss(o[1], old).round(0))


def print_checks(seen, best, mirror):
    print("MISSES in mas (east, north)")
    for n, m in zip(seen.names, misses(best[1], seen)*(seen.error/seen.scale)[:, None]):
        print("  ", n, m.round(1))
    print("ONE POSITION LEFT OUT: miss there, period, size, pole")
    for name in seen.names:
        o = fit(best[1], seen.only(lambda n: n != name), True)
        print(f"   {name} {total_miss(o[1], seen.only(lambda n: n == name))[0]:5.1f} mas  {o[1][0]:.5f} d  {o[1][1]:.0f} km ", *(f"{v:.2f}" for v in tidy(o[1])))
    print("CAN ERRORS SHARED BY THE LATE IMAGES SAVE THE OTHER TILT? chi2 with a free shift (mas), scale and rotation (0.1%, mrad)")
    for label, o in (("best", best), ("other", mirror)):
        chi2, extra = fit_with_nuisance(o[1], seen)
        print(f"   {label:5s} {chi2:7.2f}", extra.round(1))
    print("CAN A TURNING ORBIT PLANE SAVE THE OTHER TILT? chi2 by largest drift, degrees a year")
    for most in (.05, .2, .5, 1, 1.5, 2, 3):
        print(f"   {most:4.2f}: best {fit_with_drift(best[1], seen, most):6.2f}  other {fit_with_drift(mirror[1], seen, most):7.2f}")
    for hours in (22.83, 11.41):
        j2, rate = fastest_drift(best[1], hours)
        print(f"   flattening from a {hours} h spin: J2 {j2:.4f}, at most {rate:.3f} degrees a year")


def print_seasons(best, eccentric):
    rng = np.random.default_rng(1)
    print("CROSSINGS (Earth) AND SHADOWS (Sun): smallest possible separation, km")
    reach = RADIUS+MOON_RADIUS
    for name, center in (("Earth", "500@399"), ("Sun", "500@10")):
        mjd, sight = sight_lines(center, "1900-01-01", "2199-12-01", "15d")
        when = year(mjd)
        for label, o in (("circular", best), ("eccentric", eccentric)):
            near = closest(o[1], sight)
            touch = when[near < reach]
            groups = np.split(touch, np.where(np.diff(touch) > 20)[0]+1) if len(touch) else []
            print(f"  {name:5s} {label:9s} 2023-27 minimum {near[(when > 2023) & (when < 2028)].min():.0f}; below {reach:.0f} km:",
                  "; ".join(f"{g[0]:.1f} to {g[-1]:.1f}" for g in groups) or "never")
        draws = rng.multivariate_normal(best[1][:5], best[2], 1000)
        ends = np.array([season(np.r_[d, 0, 0], sight, when, rng.uniform(700, 730)+rng.uniform(80, 125)) for d in draws])
        print(f"        start and end, 95% of 1000 draws from the fit: {np.percentile(ends[:, 0], [2.5, 97.5]).round(1)} {np.percentile(ends[:, 1], [2.5, 97.5]).round(1)}")


def main():
    seen = {s: read_positions(s) for s in ("li", "li_separate", "bamberger")}
    fitted, old = seen["li"].only(used), seen["li"].only(lambda n: not used(n))
    target = seen["li_separate"].only(late)
    with ProcessPoolExecutor(5) as ex:                  # each search is one process; their prints arrive whole
        circular = ex.submit(quiet, print_circular, fitted)
        eccentric = ex.submit(quiet, print_eccentric, fitted)
        others = [ex.submit(quiet, print_prediction, s, p.only(lambda n: used(n) and not late(n)), target, old) for s, p in seen.items()]
        text, circular = circular.result()
        print(text, end="")
        text, eccentric = eccentric.result()
        print(text, end="")
        print(*(o.result()[0] for o in others), sep="", end="")
    best, mirror = circular[:2]
    print_checks(fitted, best, mirror)
    print("WITH 27 APRIL 2015 ADDED", describe(fit(best[1], seen["li"], True)), describe(fit(eccentric[0][1], seen["li"], False)), sep="\n  ")
    kg = mass(best[1])
    size = np.random.default_rng(0).normal(RADIUS, RADIUS_ERROR, 100000)
    print(f"DENSITY {density(kg):.2f} ± {np.std(density(kg, size)):.2f} g/cm3 from the radius {RADIUS:.0f} ± {RADIUS_ERROR:.0f} km alone")
    print_seasons(best, eccentric[0])


def quiet(work, *given):
    with contextlib.redirect_stdout(io.StringIO()) as text:
        out = work(*given)
    return text.getvalue(), out


if __name__ == "__main__":
    main()
