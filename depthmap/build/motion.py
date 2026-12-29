"""Share of the objects at each place today that past searches would have found where they were at the time.

Usage, after every change to data/surveys: python build/motion.py
It draws orbits through every map pixel today, moves them back to the date of each search, and looks up the
efficiency there. The result is data/motion.npz. See SOURCES.md for the assumed orbits.
"""
import copy, hashlib, multiprocessing, sys, time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from app import depth, healpix, raster, shapes  # noqa: E402
from app.curves import AU, MAGS  # noqa: E402

TODAY = 2027.0
ORBITS = 64                         # through each pixel, at each distance
CHUNK = 2048                        # pixels at a time
STEP = .2                           # years, for moving the orbits
GM = 4 * np.pi**2                   # au^3 / yr^2
RANGE = {45: (38, 50), 80: (70, 90), 150: (130, 170), 300: (270, 330), 600: (540, 660)}   # au: objects that stand for each map distance
MID_SURVEY = dict(des=2016.4)       # DES linked objects over all its seasons, so the date of one exposure says little
OBLIQUITY = np.radians(23.43928)
FILE = depth.DATA / "motion.npz"


def fingerprint():
    """Of the survey data the table was made from."""
    return hashlib.sha256(b"".join((depth.DATA / f"surveys.{x}").read_bytes() for x in ("json.gz", "npz"))).hexdigest()


def inside():
    """The fine pixels in each map pixel."""
    parent = healpix.ang2pix(raster.NSIDE, *healpix.pix2ang(raster.FINE, np.arange(12 * raster.FINE**2)))
    return np.argsort(parent, kind="stable").reshape(raster.NPIX, -1)


INSIDE = inside()


# ---- the assumed objects
def sizes(au, n, rng):
    """Semi-major axes, eccentricities, distances and radial directions of n model objects now near this distance."""
    low, high = RANGE[au]
    found = []
    while sum(len(f[0]) for f in found) < n:
        if au == 45:                # the classical belt
            a, e = rng.uniform(39.3, 48, 4 * n), np.abs(rng.normal(0, .12, 4 * n))
        else:                       # scattered and detached: any perihelion from 33 au, many more small orbits than large
            q = rng.uniform(33, high, 4 * n)
            a = q * (1 - rng.random(4 * n))**-.8
            e = 1 - q / a
        mean = rng.uniform(-np.pi, np.pi, 4 * n)
        ok = (e < .98) & (a * (1 - e) > 30) & (a < 3000) & (a * (1 + e) > low)
        a, e, mean = a[ok], e[ok], mean[ok]
        E = mean + e * np.sin(mean)
        for _ in range(15):
            E -= (E - e * np.sin(E) - mean) / (1 - e * np.cos(E))
        r = a * (1 - e * np.cos(E))
        near = (r > low) & (r < high)
        found.append((a[near], e[near], r[near], np.sign(np.sin(E[near]))))
    return [np.concatenate(x)[:n] for x in zip(*found)]


def inclinations(au, i):
    """Relative number of objects per radian of inclination i, divided by sin i."""
    rayleigh = lambda width: np.exp(-i**2 / 2 / width**2) / width**2
    mix = .4 * rayleigh(np.radians(2.6)) + .6 * rayleigh(np.radians(14)) if au == 45 else rayleigh(np.radians(16))
    return mix * i / np.maximum(np.sin(i), 1e-9)


def headings(au, latitude, u):
    """Angle between the motion and the ecliptic, for objects now at this ecliptic latitude. u: uniform numbers.

    With h the heading, cos i = cos(latitude) cos h. Spread evenly over node and argument of perihelion, orbits of
    inclination i cross a latitude with a density that leaves h with the weight p(i) / sin i.
    """
    h = np.radians(np.linspace(0, 180, 1441))
    band = np.round(latitude * 4).astype(int)
    out = np.empty_like(u)
    for b in np.unique(band):
        i = np.arccos(np.cos(np.radians(b / 4)) * np.cos(h))
        w = inclinations(au, np.minimum(i, np.pi - 1e-6))
        total = np.r_[0, np.cumsum((w[1:] + w[:-1]) / 2)]
        out[band == b] = np.interp(u[band == b], total / total[-1], h)
    return out


def orbits(au, pixels, pool, rng):
    """Heliocentric position and velocity, ecliptic, au and years, of ORBITS objects in each of these pixels today."""
    n = len(pixels) * ORBITS
    x, y, z = shapes.unit(*healpix.pix2ang(raster.FINE, INSIDE[np.repeat(pixels, ORBITS), rng.integers(0, INSIDE.shape[1], n)])).T
    out = np.stack([x, y * np.cos(OBLIQUITY) + z * np.sin(OBLIQUITY), z * np.cos(OBLIQUITY) - y * np.sin(OBLIQUITY)], 1)
    flat = np.maximum(np.hypot(out[:, 0], out[:, 1]), 1e-9)
    east = np.stack([-out[:, 1] / flat, out[:, 0] / flat, np.zeros(n)], 1)
    north = np.cross(out, east)
    even = (np.tile(np.arange(ORBITS), len(pixels)) + rng.random(n)) / ORBITS           # evenly spread headings in every pixel
    h = headings(au, np.degrees(np.arcsin(np.clip(out[:, 2], -1, 1))), even)
    k = rng.integers(0, len(pool[0]), n)
    a, e, r, side = (p[k] for p in pool)
    across = np.sqrt(GM * a * (1 - e**2)) / r
    along = side * np.sqrt(np.maximum(GM * (2 / r - 1 / a) - across**2, 0))
    up = np.sin(h) * rng.choice([-1, 1], n)
    v = along[:, None] * out + across[:, None] * (np.cos(h)[:, None] * east + up[:, None] * north)
    return r[:, None] * out, v


def pull(x):
    return -GM * x / (np.einsum("ij,ij->i", x, x)**1.5)[:, None]


def move(x, v, years):
    """Leapfrog. The steps are far shorter than any orbit here, so the error stays below an arcsecond a decade."""
    n = max(1, round(abs(years) / STEP))
    dt = years / n
    v = v + pull(x) * dt / 2
    for k in range(n):
        x = x + v * dt
        v = v + pull(x) * dt * (1 if k < n - 1 else .5)
    return x, v


def pixel_of(x, r):
    y, z = x[:, 1] / r, x[:, 2] / r
    up = y * np.sin(OBLIQUITY) + z * np.cos(OBLIQUITY)
    return healpix.ang2pix(raster.NSIDE, np.degrees(np.arctan2(y * np.cos(OBLIQUITY) - z * np.sin(OBLIQUITY), x[:, 0] / r)) % 360, np.degrees(np.arcsin(np.clip(up, -1, 1))))


# ---- the searches
class Look:
    """One date of one search. part: (k, n) when an object is looked at on only one of n dates."""

    def __init__(self, search, year, part=(0, 1)):
        self.year, self.part = round(round(year / STEP) * STEP, 1), part
        self.pixel, cover, row, eff = raster.raster(search)
        self.row = np.full(raster.NPIX, -1, np.int32)
        self.row[self.pixel] = row
        self.cover = np.zeros(raster.NPIX, np.float32)
        self.cover[self.pixel] = cover
        self.eff = np.pad(eff.astype(np.float32), ((0, 0), (0, 0), (0, 1)))         # [row, distance, magnitude], 0 past the faint end
        self.columns = [int(np.flatnonzero(e.any(0)).max(initial=-4) / 2) + 2 for e in self.eff.swapaxes(0, 1)]      # magnitudes that can be found

    def on(self, year, part):
        """The same places on another date."""
        other = copy.copy(self)
        other.year, other.part = round(round(year / STEP) * STEP, 1), part
        return other

    def chance(self, au_index, pixel, fainter, turn):
        """(objects hit, chance of finding each at the magnitudes they have today). fainter: how much dimmer they were then."""
        hit = np.flatnonzero((self.row[pixel] >= 0) & (turn % self.part[1] == self.part[0]))
        if not len(hit) or not self.columns[au_index]:
            return hit[:0], None
        columns = min(self.columns[au_index] + int(np.ceil(max(0, -fainter[hit].min()) / .2)), len(depth.COARSE))
        at = 2 * np.arange(columns) + 10 * fainter[hit][:, None]
        low = np.floor(at).astype(np.int32)
        part = (at - low).astype(np.float32)
        row, last = self.row[pixel[hit]][:, None], len(MAGS)
        p = self.eff[row, au_index, np.clip(low, 0, last)] * (1 - part) + self.eff[row, au_index, np.clip(low + 1, 0, last)] * part
        return hit, p * self.cover[pixel[hit]][:, None]


def looks(search):
    """The search split by date. A search that must see an object several times is split into its separate looks."""
    x, (first, last) = search.exact, search.info["years"]
    regions = x["regions"]
    part_of = lambda some: dict(regions=some, curves=x["curves"], best_visit=x.get("best_visit"))
    if x.get("need", 1) > 1:
        return [Look(part_of([r]), r["year"]) for r in regions]
    assert x.get("linked", 1) == 1
    if search.info["id"] in MID_SURVEY:
        return [Look(part_of(regions), MID_SURVEY[search.info["id"]])]
    if "year" not in regions[0]:                 # only the years of the whole survey are known: spread the objects over up to four of them
        dates = np.arange(first, last + 1) + .5
        dates = dates[np.unique(np.linspace(0, len(dates) - 1, min(4, len(dates))).round().astype(int))]
        whole = Look(part_of(regions), dates[0])
        return [whole.on(year, (k, len(dates))) for k, year in enumerate(dates)]
    assert not x.get("best_visit")
    dates = defaultdict(list)
    for r in regions:
        dates[round(r["year"] / STEP)].append(r)
    return [Look(part_of(some), d * STEP) for d, some in dates.items()]


def trace(au_index, pixels, seed):
    """Percent already found, [counted searches, all searches][magnitude, pixel]."""
    au, rng = AU[au_index], np.random.default_rng([seed, au_index])
    x, v = orbits(au, pixels, sizes(au, 100_000, rng), rng)
    now, year, n = np.linalg.norm(x, axis=1), TODAY, len(x)
    turn = rng.integers(0, 12, n)                # 12 divides evenly into 1, 2, 3 or 4 dates
    missed = np.ones((2, n, len(depth.COARSE)), np.float32)
    seen = {}
    by_date = defaultdict(list)
    for s, (*_, dated) in enumerate(SEARCHES):
        for look in dated:
            if look.columns[au_index]:
                by_date[look.year].append((s, look))
    for date in sorted(by_date, reverse=True):
        x, v = move(x, v, date - year)
        year, r = date, np.linalg.norm(x, axis=1)
        pixel, fainter = pixel_of(x, r), 10 * np.log10(r / now)
        for s, look in by_date[date]:
            counted, need, linked, _ = SEARCHES[s]
            hit, p = look.chance(au_index, pixel, fainter, turn)
            if not len(hit):
                continue
            if need == 1:
                for group in range(0 if counted else 1, 2):
                    missed[group][hit, :p.shape[1]] *= 1 - p
            else:                                # chance of 0, 1, ... need or more looks that found it, for the few objects hit
                for k, chance in zip(hit, p):
                    now_seen = seen.setdefault((s, k), np.eye(need + 1, 1, dtype=np.float32) * np.ones(missed.shape[2], np.float32))
                    c = np.pad(chance, (0, missed.shape[2] - len(chance)))
                    for q in range(need, 0, -1):
                        now_seen[q] = now_seen[q] * (1 if q == need else 1 - c) + now_seen[q - 1] * c
                    now_seen[0] *= 1 - c
    for (s, k), counts in seen.items():
        counted, need, linked, _ = SEARCHES[s]
        missed[0 if counted else 1:, k] *= 1 - counts[need] * linked
    share = 1 - missed.reshape(2, len(pixels), ORBITS, -1).mean(2)
    return np.round(100 * share).astype(np.uint8).transpose(0, 2, 1)


def prepare():
    """(counted, looks needed, share linked, dated looks) of every search that measures discovery."""
    global SEARCHES
    SEARCHES = [(s.info["trust"] in depth.COUNTED, s.exact.get("need", 1), s.exact.get("linked", 1.), looks(s))
                for s in depth.load()[0] if not s.info.get("depth_only")]


def main(workers=5):
    start = time.time()
    prepare()
    chunks = np.array_split(np.random.default_rng(1).permutation(raster.NPIX), -(-raster.NPIX // CHUNK))     # mixed, so that all take equally long
    found = np.zeros((2, len(AU), len(depth.COARSE), raster.NPIX), np.uint8)
    with ProcessPoolExecutor(workers, multiprocessing.get_context("fork")) as pool:
        jobs = [(i, c, pool.submit(trace, i, c, k)) for i in range(len(AU)) for k, c in enumerate(chunks)]
        for i, c, job in jobs:
            found[:, i, :, c] = job.result().transpose(2, 0, 1)
    np.savez_compressed(FILE, found=found, today=TODAY, surveys=fingerprint())
    print(f"{FILE.name}: {FILE.stat().st_size / 1e6:.1f} MB in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
