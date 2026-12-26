"""Test links of unlinked_search on detections that did not make them: follow each orbit to other nights and seasons.

    .venv/bin/python -B -m scripts.hsc.extend_arc           # -> extended.json
    .venv/bin/python -B -m scripts.hsc.extend_arc slid      # the same with all other groups moved away: the chance level

Nearest nights first. A group of the MPC's unlinked file, from any large telescope, joins if it lies in the orbit's error
ellipse, moves the right way, fits one orbit together with the rest, and few other groups could have done so by chance.
Every orbit feels the Sun and the giant planets (orbits.integrate_gravity).
"""
from __future__ import annotations

import gzip
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2

from scripts.common.orbits import MU, integrate_gravity, sun_posvel
from scripts.common.rubin_orbit import AS, basis, project
from scripts.hsc import deep_search as D, unlinked_search as U
from scripts.planet_x2.ssp_bright import MAUNAKEA, observer_xyz

SITES = {"T09": MAUNAKEA, "568": MAUNAKEA, "W84": (-70.8064, -30.1696, 2211.0), "X05": (-70.7494, -30.2446, 2694.0),
         "695": (-111.5997, 31.9583, 2097.0), "G37": (-111.4222, 34.7444, 2361.0), "309": (-70.4042, -24.6272, 2635.0)}
ERROR = {"T09": .12, "568": .15, "W84": .15}     # arcsec, one detection; .25 elsewhere
FIRST, LAST = 54100, 61500                       # MJD, where the planets' places are known
REACH = 4.0                                      # sigma
WIDEST = 900.0                                   # arcsec, larger error ellipses are not searched
CHANCE = 0.02                                    # groups expected in the ellipse by chance
FIT_P = 1e-3
SHIFT = 0.7                                      # deg in declination, for the chance level


def all_groups() -> dict:
    """Slow groups of all SITES: detections (MJD, RA, Dec), and per group the mean, drift and its error, station, name."""
    path = U.OUT / "all_groups.npz"
    if not path.exists():
        found: dict = {}
        with gzip.open(U.FILE, "rt", errors="replace") as f:
            for line in f:
                if line[77:80] in SITES and line[14] not in "sSrRvVxX" and (d := U.detection(line)) and FIRST < d[0] < LAST:
                    found.setdefault((line[5:12].strip(), line[77:80], int(d[0] - (0 if SITES[line[77:80]][0] < -120 else .3))), []).append(d[:3])
        keep = {k: np.array(sorted(v)) for k, v in found.items() if len(v) > 1}
        keep = {k: v for k, v in keep.items() if 24 * np.ptp(v[:, 0]) >= U.LEAST and U.drift(v) < U.SPEED}
        np.savez_compressed(path, rows=np.concatenate(list(keep.values())), size=[len(v) for v in keep.values()],
                            name=[k[0] for k in keep], station=[k[1] for k in keep])
    z = np.load(path)
    first = np.r_[0, np.cumsum(z["size"])[:-1]]
    return dict(rows=z["rows"], size=z["size"], first=first, name=z["name"], station=z["station"],
                mjd=np.add.reduceat(z["rows"][:, 0], first) / z["size"])


def observers(mjd: np.ndarray, station: str) -> np.ndarray:
    """Barycentric place of a telescope (AU). ssp_bright's observer is on Maunakea; the others differ by an Earth radius."""
    here = observer_xyz(mjd)[0]
    if SITES[station] is MAUNAKEA:
        return here
    from astropy import units as u
    from astropy.coordinates import EarthLocation
    from astropy.time import Time
    t = Time(mjd, format="mjd", scale="utc")
    place = lambda s: EarthLocation.from_geodetic(s[0] * u.deg, s[1] * u.deg, s[2] * u.m).get_gcrs_posvel(t)[0].xyz.to_value(u.au).T
    return here + place(SITES[station]) - place(MAUNAKEA)


class Orbit:
    """One orbit through detections (MJD, RA, Dec), errors in arcsec. State as in season_gpu, at the mean time."""

    def __init__(self, rows, error, seen, distance, start=None, ref=None):
        self.rows, self.error, self.seen = rows, error, seen
        middle = D.unit(rows[:, 1], rows[:, 2]).mean(0)
        if ref is None:
            self.ref = float(rows[:, 0].mean())
            self.frame = basis(math.degrees(math.atan2(middle[1], middle[0])), math.degrees(math.asin(middle[2] / np.linalg.norm(middle))))
        else:
            self.ref, self.frame = ref
        self.eye = observer_xyz(np.array([self.ref]))[0][0]
        self.xy = project(D.unit(rows[:, 1], rows[:, 2]) @ self.frame.T) / AS
        start = np.r_[self.xy.mean(0), 0, 0, 1 / distance, 0] if start is None else start
        scale = np.array([1e-4, 1e-4, 1e-5, 1e-5, 1e-3, 1e-5])
        got = least_squares(self.residuals, start, x_scale=scale, max_nfev=60)
        self.state, self.chi = got.x, float((got.fun[:-3] ** 2).sum())
        self.cov = np.linalg.inv(got.jac.T @ got.jac)

    def path(self, state, mjd, seen):
        r = (np.r_[state[:2], 1] / state[4]) @ self.frame + self.eye
        v = (state[[2, 3, 5]] / state[4]) @ self.frame
        return project(D.unit(*integrate_gravity(r, v, self.ref, mjd, seen)) @ self.frame.T) / AS

    def residuals(self, state):
        state = np.r_[state[:4], np.clip(state[4], 1 / 3000, 1 / 5), state[5]]
        speed = math.sqrt(MU) * state[4] ** 1.5
        off = (self.path(state, self.rows[:, 0], self.seen) - self.xy) * AS / self.error[:, None]
        return np.r_[off.ravel(), state[[2, 3, 5]] / speed]

    def p(self) -> float:
        return float(chi2.sf(self.chi, 2 * len(self.rows) - 6))

    def elements(self) -> dict:
        """a, e, inclination and perihelion from the heliocentric state."""
        r = (np.r_[self.state[:2], 1] / self.state[4]) @ self.frame + self.eye - observer_xyz(np.array([self.ref]))[1][0]
        v = (self.state[[2, 3, 5]] / self.state[4]) @ self.frame - sun_posvel(self.ref)[1]
        size, h = np.linalg.norm(r), np.cross(r, v)
        a, e = 1 / (2 / size - v @ v / MU), np.linalg.norm(np.cross(v, h) / MU - r / size)
        tilt = math.radians(23.4392911)
        pole = (h[2] * math.cos(tilt) - h[1] * math.sin(tilt)) / np.linalg.norm(h)
        out = dict(r=size, a=a, e=e, q=a * (1 - e), i=math.degrees(math.acos(pole)), r_error=math.sqrt(self.cov[4, 4]) / self.state[4] ** 2)
        return {k: round(float(x), 3) for k, x in out.items()}


def rows_of(g: dict, k: int) -> np.ndarray:
    return g["rows"][g["first"][k]:g["first"][k] + g["size"][k]]


def points(g: dict, ks: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detections, errors and telescope places of groups ks."""
    return (np.concatenate([rows_of(g, k) for k in ks]),
            np.concatenate([np.full(g["size"][k], ERROR.get(g["station"][k], .25)) for k in ks]),
            np.concatenate([observers(rows_of(g, k)[:, 0], g["station"][k]) for k in ks]))


def follow(job) -> dict:
    """The orbit of one link of unlinked_search, extended."""
    link, shift = job
    g = all_groups()
    own = [next(k for k in np.flatnonzero(g["name"] == n) if abs(g["mjd"][k] - t) < .3) for n, t in zip(link["names"], link["mjd"])]
    orbit = Orbit(*points(g, own), link["distance_au"])
    orbit = Orbit(*points(g, own), None, orbit.state, (orbit.ref, orbit.frame))
    fit = lambda o: dict(o.elements(), chi=round(o.chi, 1), p=round(o.p(), 4), detections=len(o.rows))
    longer, others = extend(orbit, own, g, shift)
    when = g["mjd"][own + others]
    return dict(link, first_fit=fit(orbit), orbit=fit(longer), arc_days=round(float(np.ptp(when)), 1),
                added=[[str(g["name"][k]), str(g["station"][k]), round(float(g["mjd"][k]), 2)] for k in others],
                all_names=[str(g["name"][k]) for k in own + others])


def extend(orbit: Orbit, own: list[int], g: dict, shift: float = 0.0) -> tuple[Orbit, list[int]]:
    """Add groups of g, except its own, until nothing more fits. shift (deg) moves the others in declination."""
    mean = np.stack([np.add.reduceat(g["rows"][:, c], g["first"]) / g["size"] for c in (1, 2)], 1)
    mean[:, 1] += shift
    away = np.linalg.norm(D.unit(*mean.T) - orbit.frame[2], axis=1)
    pool = np.setdiff1d(np.flatnonzero(away < math.radians(20)), np.array(own, int))
    tried, others = set(), []
    while True:
        when = orbit.rows[:, 0]
        gap = np.maximum(0, np.maximum(g["mjd"][pool] - when.max(), when.min() - g["mjd"][pool]))
        nights, at = np.unique(np.round(g["mjd"][pool]), return_inverse=True)
        half = np.linalg.cholesky(orbit.cov)
        seen = observer_xyz(np.r_[nights, nights + .1])[0]
        run = lambda s: orbit.path(s, np.r_[nights, nights + .1], seen) * AS
        base = run(orbit.state)
        n = len(nights)
        spread = np.stack([run(orbit.state + half[:, i])[:n] - base[:n] for i in range(6)], -1)
        size = np.einsum("nai,nbi->nab", spread, spread) + np.eye(2) * .5 ** 2
        speed = (base[n:] - base[:n]) / .1
        off = project(D.unit(*mean[pool].T) @ orbit.frame.T) - (base[at] + speed[at] * (g["mjd"][pool] - nights[at])[:, None])
        area = np.sqrt(np.linalg.det(size))[at]
        near = np.flatnonzero((np.einsum("na,nab,nb->n", off, np.linalg.inv(size)[at], off) < REACH ** 2)
                              & (np.sqrt(np.linalg.eigvalsh(size)[at, 1]) < WIDEST) & ~np.isin(pool, list(tried)))
        added = False
        for j in near[np.lexsort((area[near], gap[near]))]:
            k = int(pool[j])
            tried.add(k)
            rows = rows_of(g, k) + [0, 0, shift]
            hours = rows[:, 0] - rows[:, 0].mean()
            slope = np.array([np.polyfit(hours, c, 1)[0] for c in project(D.unit(rows[:, 1], rows[:, 2]) @ orbit.frame.T).T])
            loose = .3 / math.sqrt((hours ** 2).sum())
            if np.linalg.norm(slope - speed[at[j]]) > 4 * loose + 1:
                continue
            crowd = (np.abs(g["mjd"][pool] - g["mjd"][k]) < .5) & (np.linalg.norm(off - off[j], axis=1) < 3600)
            chance = (crowd.sum() - 1) * REACH ** 2 * area[j] / 3600 ** 2 * min(1, ((4 * loose + 1) / (U.SPEED * 24)) ** 2)
            if chance > CHANCE:
                continue
            more = [np.concatenate([a, b]) for a, b in zip((orbit.rows, orbit.error, orbit.seen),
                    (rows, np.full(len(rows), ERROR.get(g["station"][k], .25)), observers(rows[:, 0], g["station"][k])))]
            new = Orbit(*more, None, orbit.state, (orbit.ref, orbit.frame))
            if chi2.sf(max(0, new.chi - orbit.chi), 2 * len(rows)) > FIT_P and new.p() > FIT_P:
                orbit, added = new, True
                others.append(k)
                break
        if not added:
            break
    return orbit, others


def main(slid: bool) -> None:
    g = U.load()
    links = json.loads((U.OUT / "real.json").read_text())
    for x in links:
        x["mjd"] = [float(g["all"][k, 3]) for k in x["groups"]]
    links = [x for x in links if min(x["mjd"]) > FIRST]
    all_groups()
    with ProcessPoolExecutor(6) as pool:
        out = list(pool.map(follow, [(x, SHIFT if slid else 0.0) for x in links]))
    (U.OUT / ("extended_slid.json" if slid else "extended.json")).write_text(json.dumps(out))
    print(len(out), "links;", sum(bool(x["added"]) for x in out), "extended, by", sum(len(x["added"]) for x in out), "groups")


if __name__ == "__main__":
    main(sys.argv[1:] == ["slid"])
