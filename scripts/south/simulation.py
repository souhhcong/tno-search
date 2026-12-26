"""Simulated dwarf planets, detected at the real exposures as the catalogue would list them.

They have H < 5 and are bright enough for the catalogue, move like known distant bodies, are lost at the rate at which
the catalogue loses real stars of the same brightness (`kept_share`), miss whole nights, and go on beyond their patch
wherever sky is to be searched. The checks behind these choices are in docs/south-dwarf-plan.md, "Is the simulation
realistic?".
"""
from __future__ import annotations

import gzip
import math
from functools import lru_cache

import numpy as np
import pandas as pd

from scripts.common.orbits import CL, MU, PULLS, _pull_positions
from scripts.common.rubin_orbit import MASSES
from scripts.rubin.season_search import unit
from scripts.south import coverage as V
from scripts.south.catalogue import OUT, ROOT, Patch
from scripts.south.detections import COLOUR, MAG_COLUMN, SEED, shaped, with_exposure

DISTANCES = 40.0, 60.0, 90.0, 130.0
BODIES = 500                # per distance
MOST_H, LEAST_H = 5.0, -1.2     # a dwarf planet; Eris
H_SLOPE = 0.6               # bodies grow 10^0.6 per mag: known ones beyond 30 AU with H 3 to 5
FAINTEST = 22.5             # V, the catalogue's limit for this search
LOST_NIGHTS = 0.20          # nights missing whole: 18% too few known asteroids, 5 of 19 nights of 2010 FX86 and Dziewanna
SCATTER = 0.065             # arcsec per axis; faint stars show 0.04, and 0.08 near the depth limit
COLOUR_SPREAD = MAG_SCATTER = 0.1
MARGIN = np.arange(-4, 1.01, 0.25)      # star magnitude minus the exposure's depth95
ORBITS = ROOT / "data" / "rubin" / "mpc" / "MPCORB.DAT.gz"
BEYOND = 36.0               # AU, known bodies now farther than this lend their motion
ALIKE = 100                 # known bodies nearest in distance to draw a speed from
STEP = 20.0                 # days between the computed points of an orbit
POLE = np.array([0, -math.sin(math.radians(23.4392911)), math.cos(math.radians(23.4392911))])


def known_motions() -> pd.DataFrame:
    """Distance (AU), speed over escape speed, radial share of the speed and inclination of the known distant bodies."""
    out = []
    with gzip.open(ORBITS, "rt", errors="ignore") as lines:
        for line in lines:
            try:
                a, e, anomaly, inclination = float(line[92:103]), float(line[70:79]), math.radians(float(line[26:35])), float(line[59:68])
            except ValueError:
                continue
            if a < 30 or e >= 1:
                continue
            x = anomaly + e * math.sin(anomaly)
            for _ in range(100):
                x -= (x - e * math.sin(x) - anomaly) / (1 - e * math.cos(x))
            r = a * (1 - e * math.cos(x))
            if r > BEYOND:
                speed = math.sqrt(1 - r / (2 * a))
                out.append((r, speed, abs(e * math.sin(x)) * math.sqrt(a / (2 * r)) / speed, inclination))
    return pd.DataFrame(out, columns=["distance", "speed", "radial", "inclination"])


def velocity(start: np.ndarray, known: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """AU per day at `start`: the speed and radial share of a known body about as far out, and the inclination of any
    known body that can reach this ecliptic latitude."""
    r = np.linalg.norm(start)
    up = start / r
    latitude = math.asin(up @ POLE)
    alike = known.iloc[rng.choice(np.argsort(np.abs(np.log(known.distance.values / r)))[:ALIKE])]
    tilt = np.radians(known.inclination.values)
    inclination = rng.choice(tilt[np.sin(tilt) > abs(math.sin(latitude))])
    heading = math.acos(math.cos(inclination) / math.cos(latitude)) * rng.choice([-1, 1])
    east = np.cross(POLE, up) / math.cos(latitude)
    across = math.cos(heading) * east + math.sin(heading) * np.cross(up, east)
    way = rng.choice([-1, 1]) * alike.radial * up + math.sqrt(1 - alike.radial ** 2) * across
    return way * alike.speed * math.sqrt(2 * MASSES.sum() / r)


def brightness(sun: float, earth: float, rng: np.random.Generator, faintest: float = FAINTEST) -> tuple[float, float]:
    """H and V of a dwarf planet at these distances (AU) that is no fainter than `faintest`."""
    dimming = 5 * math.log10(sun * earth)
    least, most = (10 ** (H_SLOPE * h) for h in (LEAST_H, min(MOST_H, faintest - dimming)))
    h = math.log10(rng.uniform(least, most)) / H_SLOPE
    return h, h + dimming


@lru_cache(None)
def kept_share(patch: Patch) -> tuple[np.ndarray, float]:
    """Chance to keep a star by its magnitude minus the exposure's depth95, and fixed sources per square degree."""
    s = with_exposure(pd.read_parquet(OUT / patch.name / "stars.parquet"), patch)
    s["good"] = shaped(s)
    chips = pd.read_parquet(OUT / patch.name / "chips.parquet").merge(V.exposures(patch)[["exposure"]], on="exposure")
    stars = s.groupby("objectid").agg(ra=("ora", "first"), dec=("odec", "first"), width=("fwhm", "median"), seeing=("fwhm_exposure", "median"),
                                      **{c: (c, "first") for c in MAG_COLUMN.values()})
    density = len(stars) / np.ptp(stars.dec) ** 2
    stars = stars[stars.width < 1.4 * stars.seeing]
    stars = stars.sample(min(len(stars), 1500), random_state=SEED)
    seen = set(zip(s.objectid[s.good], s.exposure[s.good]))
    got, every = np.zeros(len(MARGIN) - 1), np.zeros(len(MARGIN) - 1)
    for exposure, own in chips.groupby("exposure"):
        here = stars[V.on_chips(own, stars.ra.values, stars.dec.values)]
        mag = here[MAG_COLUMN[own["filter"].iloc[0]]].values
        k = np.searchsorted(MARGIN, mag - own.depth95.median()) - 1
        for star, bin_ in zip(here.index[(mag < 50) & (k >= 0) & (k < len(got))], k[(mag < 50) & (k >= 0) & (k < len(got))]):
            every[bin_] += 1
            got[bin_] += (star, exposure) in seen
    return got / np.maximum(every, 1), density


def simulate(patch: Patch, stream: int = 0, losses: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Catalogue rows of the simulated bodies, and the bodies. Each distance has its own random numbers. Without `losses`
    every exposure deep enough shows them."""
    known = known_motions()
    rows, bodies = zip(*(simulate_at(patch, k, stream, known, losses) for k in range(len(DISTANCES))))
    return pd.concat(rows, ignore_index=True), pd.concat(bodies, ignore_index=True)


def pull(t: np.ndarray, place: np.ndarray) -> np.ndarray:
    """Acceleration (AU per day squared) of each body at its own time by the Sun and the giant planets."""
    away = _pull_positions()(t) - place[:, None, :]
    return (MU * np.array(list(PULLS.values()))[:, None] * away / np.linalg.norm(away, axis=2, keepdims=True) ** 3).sum(1)


def orbits(start: np.ndarray, speed: np.ndarray, ref: np.ndarray, first: float, last: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Places and speeds (body, step, xyz) of all bodies every STEP days from `begin` on, by Runge-Kutta steps from each
    body's own reference time. test_simulation.py compares them with common.orbits.integrate_gravity."""
    back, ahead = (int(np.ceil(max(x, 0) / STEP)) + 2 for x in (ref.max() - first, last - ref.min()))
    place, moving = np.empty((2, len(ref), back + ahead + 1, 3))
    for step, count in ((-STEP, back), (STEP, ahead)):
        x, v, t = start.copy(), speed.copy(), ref.copy()
        place[:, back], moving[:, back] = x, v
        for i in range(1, count + 1):
            a1 = pull(t, x)
            a2 = pull(t + step / 2, x + step / 2 * v)
            a3 = pull(t + step / 2, x + step / 2 * v + step ** 2 / 4 * a1)
            a4 = pull(t + step, x + step * v + step ** 2 / 2 * a2)
            x, v, t = x + step * v + step ** 2 / 6 * (a1 + a2 + a3), v + step / 6 * (a1 + 2 * a2 + 2 * a3 + a4), t + step
            place[:, back + i * int(np.sign(step))], moving[:, back + i * int(np.sign(step))] = x, v
    return place, moving, ref - back * STEP


def seen_from(orbit: tuple[np.ndarray, np.ndarray, np.ndarray], body: np.ndarray, t: np.ndarray, telescope: np.ndarray) -> np.ndarray:
    """Vector (AU) from the telescope to the body, one per row of body, time and telescope, with light time."""
    place, moving, begin = orbit
    late = np.zeros(len(t))
    for _ in range(3):
        steps = (t - late - begin[body]) / STEP
        i = steps.astype(int)
        f = (steps - i)[:, None]
        x = ((1 + 2 * f) * (1 - f) ** 2 * place[body, i] + f * (1 - f) ** 2 * STEP * moving[body, i]
             + f ** 2 * (3 - 2 * f) * place[body, i + 1] + f ** 2 * (f - 1) * STEP * moving[body, i + 1]) - telescope
        late = np.linalg.norm(x, axis=1) / CL
    return x


def simulate_at(patch: Patch, k: int, stream: int, known: pd.DataFrame, losses: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    distance, rng, e = DISTANCES[k], np.random.default_rng([SEED, stream, k]), V.all_exposures(patch)
    keep, density = kept_share(patch.stars_from)
    hidden = density * math.pi / 3600 ** 2      # chance that a fixed source lies within 1 arcsec
    r0, r1, d0, d1 = patch.box()
    telescope, tdb = e[["ox", "oy", "oz"]].values, e.tdb.values

    ref = rng.choice(np.flatnonzero(e.own), BODIES)
    ra, dec = rng.uniform(r0, r1, BODIES), rng.uniform(d0, d1, BODIES)
    while (outside := ~patch.holds(ra, dec)).any():     # never for a square patch
        ra[outside], dec[outside] = rng.uniform(r0, r1, outside.sum()), rng.uniform(d0, d1, outside.sum())
    start = telescope[ref] + distance * unit(ra, dec)
    speed = np.array([velocity(x, known, rng) for x in start])
    h, v = np.array([brightness(float(np.linalg.norm(x)), distance, rng, min(FAINTEST, patch.faintest)) for x in start]).T
    colour = np.array(list(COLOUR.values())) + rng.normal(0, COLOUR_SPREAD, (BODIES, len(COLOUR)))
    nights, night = np.unique(e.night.values, return_inverse=True)
    held = rng.random((BODIES, len(nights))) >= (LOST_NIGHTS if losses else 0)

    orbit = orbits(start, speed, tdb[ref], tdb[0], tdb[-1])
    body, i = np.nonzero(held[:, night])
    line = seen_from(orbit, body, tdb[i], telescope[i])
    ra, dec = np.degrees(np.arctan2(line[:, 1], line[:, 0])) % 360, np.degrees(np.arcsin(line[:, 2] / np.linalg.norm(line, axis=1)))
    near = V.apart(ra, dec, e.ra.values[i], e.dec.values[i]) < V.FIELD
    body, i, ra, dec = body[near], i[near], ra[near], dec[near]
    seen = V.covered(patch, i, ra, dec)
    body, i, ra, dec = body[seen], i[seen], ra[seen], dec[seen]

    mag = v[body] + colour[body, pd.Index(COLOUR).get_indexer(e["filter"].values[i])]
    margin = mag - e.depth95.values[i]
    share = keep[np.clip(np.searchsorted(MARGIN, margin) - 1, 0, len(keep) - 1)] * (1 - hidden) if losses else 1
    found = (rng.random(len(i)) < share) & (margin <= MARGIN[-1])
    body, i, ra, dec, mag = body[found], i[found], ra[found], dec[found], mag[found]
    east, north = rng.normal(0, SCATTER / 3600, (2, len(i)))
    number = body + k * BODIES
    rows = pd.DataFrame(dict(exposure=e.exposure.values[i], ra=ra + east / np.cos(np.radians(dec)), dec=dec + north, mjd=e.mjd.values[i],
                             mag_auto=mag + rng.normal(0, MAG_SCATTER, len(i)), magerr_auto=MAG_SCATTER, flags=0,
                             objectid=[f"body{b}" for b in number], measid=[f"body{b}.{x}" for b, x in zip(number, i)], body=number))
    return rows, pd.DataFrame(dict(body=np.arange(BODIES) + k * BODIES, distance=distance, v=v, h=h))
