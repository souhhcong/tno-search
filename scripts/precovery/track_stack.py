"""Search the maps of track_maps.py along every orbit through two old positions.

    track_stack.py controls N     N searches with every few nights displaced at random: no real object can add up
    track_stack.py cutoff         the detection cutoff from all controls so far -> cutoff.json
    track_stack.py fakes N        recovery of N artificial objects, r 23-26, added to displaced maps
    track_stack.py real           the search itself, against cutoff.json

The scan steps through distance, radial speed and drift. For each it stacks the whole patch of allowed positions
with whole-pixel shifts, then the strongest places are refined with all six orbit numbers free.
"""

import argparse
import ctypes as ct
import json
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
import two_point_orbits as orbits
from two_point_orbits import AKARI, ARCSEC, IRAS, KMS_IN_AU_PER_YEAR

HOME = Path("data/precovery/iras_akari")
MAPS = HOME / "maps"
# Magnitudes to add to a band's solar colour. Neptune's albedo is about 0.5, 0.3, 0.08, 0.04, 0.04 in g, r, i, z, Y.
COLOURS = {"solar": {}, "methane": {"g": -0.55, "i": 1.4, "z": 2.2, "Y": 2.2}}
NEAR, FAR, RADIAL_KMS = 300.0, 900.0, 2.5
SLIP = 0.4             # arcsec, largest shift one grid step may cause at the ends of the data
SEASON_SLIP = 0.2      # arcsec, the same limit for orbits stacked together within a season
CHI2 = 13.3            # both old positions together, 99% for four numbers
CLIP = 4.0             # sigma, the most one exposure may add
FLOOR = 5.5            # scan scores kept for refinement
HALF_SPAN = 2.65       # years from the middle of the data to its ends
FALSE_ALARMS = 0.01    # expected per search at the cutoff
TAIL_START = 6.4       # control peaks above this set the cutoff
GROUP_DAYS = 2.0       # exposures closer than this are displaced together in controls
SAME_TRACK = 1.5       # arcsec RMS between a found orbit and the true one
THREADS = 9


class Exposure(ct.Structure):
    _fields_ = [("psi", ct.POINTER(ct.c_float)), ("phi", ct.POINTER(ct.c_float)), ("ny", ct.c_int), ("nx", ct.c_int),
                *[(n, ct.c_double) for n in ("west", "south", "step", "t", "ox", "oy", "oz")]]


class Limits(ct.Structure):
    _fields_ = [("least", ct.c_int), *[(n, ct.c_double) for n in ("near", "far", "reach", "energy")], ("old", Exposure)]


@cache
def library():
    """track_stack.m scans on the GPU, track_stack.c scores and refines single orbits on the CPU."""
    source = Path(__file__)
    with tempfile.TemporaryDirectory() as tmp:
        built = Path(tmp) / "track_stack.dylib"
        subprocess.run(["cc", "-O3", "-mcpu=native", "-fobjc-arc", "-dynamiclib", "-framework", "Metal", "-framework", "Foundation",
                        str(source.with_suffix(".c")), str(source.with_suffix(".m")), "-o", str(built)], check=True)
        lib = ct.CDLL(str(built))
    d, i, n = (np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS") for t in (np.float64, np.int32, np.int64))
    lib.setup.argtypes = [ct.c_char_p]
    lib.scan.argtypes = [ct.POINTER(Exposure), ct.c_int, i, ct.c_int, d, d, d, n, ct.c_long, d]
    lib.score.argtypes = [ct.POINTER(Exposure), ct.c_int, d, ct.c_void_p]
    lib.score.restype = ct.c_double
    lib.refine.argtypes = [ct.POINTER(Exposure), ct.c_int, ct.POINTER(Limits), d, ct.c_long, d, d]
    if lib.setup(source.with_suffix(".metal").read_bytes()):
        raise RuntimeError("the GPU scan could not start")
    return lib


class Stack:
    """The exposures of a search. displaced moves each map by its own (x, y) arcsec."""

    def __init__(self, maps, displaced=None):
        self.lib, self.maps = library(), maps
        self.mjd = np.array([m["mjd"] for m in maps])
        obs = orbits.observer(self.mjd)
        self.c = (Exposure * len(maps))()
        self.held = []
        for k, m in enumerate(maps):
            limit = CLIP * np.sqrt(m["phi"])
            psi = np.ascontiguousarray(np.clip(m["psi"], -limit, limit), np.float32)
            phi = np.ascontiguousarray(m["phi"], np.float32)
            self.held.append((psi, phi))
            dx, dy = (0.0, 0.0) if displaced is None else displaced[k]
            self.c[k] = Exposure(psi.ctypes.data_as(ct.POINTER(ct.c_float)), phi.ctypes.data_as(ct.POINTER(ct.c_float)),
                                 *psi.shape, m["west"] + dx, m["south"] + dy, m["step"], (m["mjd"] - orbits.T_REF) / orbits.YEAR,
                                 obs[k, 0] / ARCSEC, obs[k, 1] / ARCSEC, obs[k, 2])

    def scan(self, jobs):
        """Strongest place in each job's box: score, a, b. Jobs of one distance and radial speed must be adjacent."""
        t = (self.mjd - orbits.T_REF) / orbits.YEAR
        season = np.floor(t + 0.4).astype(np.int32)  # breaks fall in August to May gaps
        season = np.unique(season, return_inverse=True)[1].astype(np.int32)
        n = season.max() + 1
        mid = np.array([np.ptp(t[season == s]) / 2 + t[season == s].min() for s in range(n)])
        half = np.array([np.ptp(t[season == s]) / 2 for s in range(n)])
        cell = 2 * SEASON_SLIP / np.maximum(half, 0.02)
        starts = np.concatenate([[0], np.nonzero(np.any(np.diff(jobs[:, :2], axis=0) != 0, axis=1))[0] + 1, [len(jobs)]]).astype(np.int64)
        best = np.empty((len(jobs), 3))
        failed = self.lib.scan(self.c, len(self.c), season, n, mid, cell, np.ascontiguousarray(jobs), starts, len(starts) - 1, best)
        if failed:
            raise RuntimeError(f"the GPU scan failed ({failed})")
        return best

    def refine(self, starts, limits=None):
        """starts is n x 6. Returns refined orbits and their scores, 0 where no orbit within the limits was found."""
        p = np.array(starts, float, order="C")
        scores = np.empty(len(p))
        g = p[:, 2].mean() if len(p) else 1 / 600
        size = np.array([.25, .25, SLIP / 2 * ARCSEC, SLIP / 2 / HALF_SPAN, SLIP / 2 / HALF_SPAN, SLIP / 2 * ARCSEC / g / HALF_SPAN])
        cuts = np.array_split(np.arange(len(p)), max(1, min(len(p), THREADS * 4)))
        def run(i):
            if len(i):
                q, s = p[i].copy(), np.empty(len(i))
                self.lib.refine(self.c, len(self.c), limits, q, len(i), size, s)
                p[i], scores[i] = q, s
        with ThreadPoolExecutor(THREADS) as ex:
            list(ex.map(run, cuts))
        return p, scores

    def nights(self, orbit):
        """psi and phi of each exposure on this orbit."""
        used = np.zeros((len(self.c), 2))
        self.lib.score(self.c, len(self.c), np.array(orbit, float), used.ctypes.data)
        return used


def old_positions():
    return [(np.array(orbits.to_plane(s.ra, s.dec)), s) for s in (IRAS, AKARI)]


def mismatch(orbit):
    """Smallest chi-square of an orbit against the IRAS and AKARI positions, over the IRAS dates."""
    total = 0.0
    for at, s in old_positions():
        dates = np.linspace(s.start, s.end, 25 if s.end > s.start else 1)
        d = np.stack(orbits.predict(orbit, dates), -1) - at
        total += np.einsum("ij,jk,ik->i", d, s.inverse_covariance(), d).min()
    return float(total)


def grid(pixel, near=NEAR, far=FAR):
    """Scan jobs: g, gd, va, vb and the box of positions that keeps both old sightings within CHI2."""
    (iras, si), (akari, sa) = old_positions()
    pi, pa = si.inverse_covariance(), sa.inverse_covariance()
    total = np.linalg.inv(pi + pa)
    drift = 2 * SLIP / HALF_SPAN
    ta = (sa.start - orbits.T_REF) / orbits.YEAR
    dates = np.linspace(si.start, si.end, 12)
    obs_i, obs_a = orbits.observer(dates), orbits.observer(sa.start)[0]
    ti = (dates - orbits.T_REF) / orbits.YEAR
    jobs = []
    for g in np.arange(1 / far, 1 / near, 2 * SLIP * ARCSEC):
        widest = RADIAL_KMS * KMS_IN_AU_PER_YEAR * g
        n = int(np.ceil(widest * g / ARCSEC * HALF_SPAN / SLIP))
        for gd in (np.arange(n) - (n - 1) / 2) * 2 * widest / n:
            a = akari * (1 + gd * ta - g * obs_a[2]) + g * obs_a[:2] / ARCSEC
            i = iras * (1 + gd * ti - g * obs_i[:, 2])[:, None] + g * obs_i[:, :2] / ARCSEC
            nominal = (a - i) / (ta - ti)[:, None]
            reach = np.sqrt(CHI2 * np.diag(np.linalg.inv(pi) + np.linalg.inv(pa))) / (ta - ti.mean())
            v0, v1 = nominal.min(0) - reach, nominal.max(0) + reach
            va, vb = (c.ravel() for c in np.meshgrid(np.arange(v0[0], v1[0] + drift, drift), np.arange(v0[1], v1[1] + drift, drift)))
            v = np.stack([va, vb], -1)
            lo, hi = np.full(v.shape, np.inf), np.full(v.shape, -np.inf)
            for i_, t_ in zip(i, ti):  # da is the offset at AKARI, da + d the offset at IRAS
                d = a - v * (ta - t_) - i_
                centre = -d @ pi @ total
                chi = np.einsum("ij,jk,ik->i", centre, pa, centre) + np.einsum("ij,jk,ik->i", centre + d, pi, centre + d)
                room = np.sqrt(np.maximum(CHI2 - chi, 0))[:, None] * np.sqrt(np.diag(total))
                ok = chi < CHI2
                lo[ok], hi[ok] = np.minimum(lo, centre - room)[ok], np.maximum(hi, centre + room)[ok]
            ok = np.isfinite(lo[:, 0])
            start = a - v[ok] * ta + lo[ok]
            size = np.ceil((hi - lo)[ok] / pixel) + 1
            jobs.append(np.column_stack([np.full(ok.sum(), g), np.full(ok.sum(), gd), v[ok], start, size]))
    return np.vstack(jobs)


def positions(orbit, mjd):
    return np.stack(orbits.predict(orbit, mjd), -1)


def distinct(found, scores, mjd, apart=2.0):
    """Strongest orbit of each group whose tracks stay within `apart` arcsec RMS of it."""
    order = np.argsort(-scores)
    tracks = np.stack([positions(o, mjd) for o in found[order]]).reshape(len(order), -1)
    tracks -= tracks.mean(0)
    size = (tracks**2).sum(1)
    left, kept = np.ones(len(order), bool), []
    for i in range(len(order)):
        if left[i]:
            kept.append((found[order[i]], float(scores[order[i]])))
            left &= size + size[i] - 2 * tracks @ tracks[i] > apart**2 * len(mjd)
    return kept


def allowed(orbit):
    speed = abs(orbit[5] / orbit[2]) / KMS_IN_AU_PER_YEAR
    return 1 / FAR * .99 <= orbit[2] <= 1 / NEAR * 1.01 and speed <= RADIAL_KMS * 1.1 and mismatch(orbit) <= CHI2 * 1.1


def search(stack, jobs, floor=FLOOR, most=6000):
    """Refined, allowed, distinct orbits, strongest first."""
    best = stack.scan(jobs)
    keep = np.nonzero(best[:, 0] >= floor)[0]
    keep = keep[np.argsort(-best[keep, 0])][:most]
    if not len(keep):
        return []
    starts = np.column_stack([best[keep, 1:], jobs[keep, 0], jobs[keep, 2:4], jobs[keep, 1]])
    found, scores = stack.refine(starts)
    ok = np.array([allowed(o) for o in found])
    if not ok.any():
        return []
    return distinct(found[ok], scores[ok], stack.mjd)


def load(colours="solar"):
    """The maps, in units of an r = 25 object of these colours."""
    out = []
    for row in json.loads((MAPS / "summary.json").read_text()):
        with np.load(MAPS / f"{row['key']}.npz") as z:
            m = {n: z[n] if z[n].ndim else float(z[n]) for n in z.files} | {"key": row["key"]}
        flux = np.float32(10**(-0.4 * COLOURS[colours].get(row["band"], 0)))
        out.append(m | {"psi": m["psi"] * flux, "phi": m["phi"] * flux**2})
    return out


def results(colours):
    """Where a search keeps its controls, cutoff, artificial objects and result."""
    home = HOME if colours == "solar" else HOME / colours
    home.mkdir(exist_ok=True)
    return home


def displacements(mjd, rng, least=10.0, most=30.0):
    """Random shifts, shared by exposures with no gap over GROUP_DAYS between them. A distant object hardly moves
    over a few nights, so leftover star light at one place adds up there in the real search, and must here too."""
    order = np.argsort(mjd)
    group = np.empty(len(mjd), int)
    group[order] = np.concatenate([[0], np.cumsum(np.diff(np.asarray(mjd)[order]) > GROUP_DAYS)])
    r, a = rng.uniform(least, most, len(mjd)), rng.uniform(0, 2 * np.pi, len(mjd))
    return np.stack([r * np.cos(a), r * np.sin(a)], -1)[group]


def add_objects(maps, orbs, mags):
    """Copies of the maps with r-magnitude objects on these orbits, using each exposure's own star profile."""
    out = []
    for m in maps:
        fine = int(round(m["step"] / 0.25))
        n = m["psf"].shape[0] // 2
        blend = fftconvolve(m["psf"], m["psf"][::-1, ::-1])  # what the matched filter makes of a star
        blend /= (m["psf"]**2).sum()
        psi = m["psi"].copy()
        reach = n // fine
        for o, r in zip(orbs, mags):
            x, y = orbits.predict(o, np.array([m["mjd"]]))
            i, j = (x[0] - m["west"]) / m["step"], (y[0] - m["south"]) / m["step"]
            a, b = int(round(i)), int(round(j))
            if a - reach < 0 or b - reach < 0 or a + reach >= psi.shape[1] or b + reach >= psi.shape[0]:
                continue
            dy, dx = np.mgrid[-reach:reach + 1, -reach:reach + 1]
            at = [(dy + b - j) * fine + 2 * n, (dx + a - i) * fine + 2 * n]
            s = (slice(b - reach, b + reach + 1), slice(a - reach, a + reach + 1))
            psi[s] += 10**(-0.4 * (r - 25)) * ndi.map_coordinates(blend, at, order=1) * m["phi"][s]
        out.append(m | {"psi": psi.astype(np.float32)})
    return out


def controls(n, seed, colours):
    maps, out = load(colours), results(colours) / "controls.jsonl"
    mjd = [m["mjd"] for m in maps]
    jobs = grid(maps[0]["step"])
    for i in range(n):
        start = time.time()
        found = search(Stack(maps, displacements(mjd, np.random.default_rng([seed, i]))), jobs)
        row = dict(seed=seed, control=i, scores=[round(s, 3) for _, s in found[:300]], seconds=round(time.time() - start, 1))
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(i, "strongest", row["scores"][:3], "peaks", len(found), row["seconds"], "s", flush=True)


def cutoff(colours, false_alarms=FALSE_ALARMS):
    """Score that noise passes this many times per search. The controls' peaks above TAIL_START fall off
    exponentially in score**2 / 2, as Gaussian noise does, and the fit extends that beyond the last peak."""
    rows = [json.loads(line) for line in (results(colours) / "controls.jsonl").read_text().splitlines()]
    top = np.array([s for r in rows for s in r["scores"] if s > TAIL_START])
    rate = 1 / np.mean((top**2 - TAIL_START**2) / 2)
    each = len(top) / len(rows)
    score = float(np.sqrt(TAIL_START**2 + 2 * np.log(each / false_alarms) / rate))
    return dict(cutoff=round(score, 3), controls=len(rows), peaks_per_control=round(each, 1), rate=round(float(rate), 3),
                strongest=sorted((r["scores"][0] for r in rows if r["scores"]), reverse=True))


def fakes(n, seed, colours):
    """Objects at r 23 to 26 on random orbits, one at a time, in displaced maps. Only the grid around each is scanned."""
    maps, limit = load(colours), json.loads((results(colours) / "cutoff.json").read_text())["cutoff"]
    jobs, rng = grid(maps[0]["step"]), np.random.default_rng([seed, 1])
    rows = []
    while len(rows) < n:
        orbit, r = orbits.draw(1, rng)[:, 0], float(rng.uniform(23, 26))
        moved = displacements([m["mjd"] for m in maps], rng)
        quiet = [m | {"west": m["west"] + d[0], "south": m["south"] + d[1]} for m, d in zip(maps, moved)]
        stack = Stack(add_objects(quiet, [orbit], [r]))
        radial = 2 * SLIP * ARCSEC / orbit[2] / HALF_SPAN
        near = jobs[(np.abs(jobs[:, 0] - orbit[2]) <= 6 * SLIP * ARCSEC) & (np.abs(jobs[:, 1] - orbit[5]) <= 1.6 * radial)]
        true = positions(orbit, stack.mjd)
        best = 0.0
        for o, s in search(stack, near, most=400):
            if np.sqrt(((positions(o, stack.mjd) - true)**2).sum(1).mean()) < SAME_TRACK:
                best = max(best, s)
        rows.append(dict(r=round(r, 3), au=round(1 / orbit[2], 1), exposures=int((stack.nights(orbit)[:, 1] > 0).sum()),
                         score=round(best, 3), found=best >= limit))
    (results(colours) / "fakes.json").write_text(json.dumps(dict(seed=seed, cutoff=limit, fakes=rows)))
    r, found = np.array([f["r"] for f in rows]), np.array([f["found"] for f in rows])
    for lo in np.arange(23, 26, .25):
        b = (r >= lo) & (r < lo + .25)
        print(f"r {lo:.2f}-{lo + .25:.2f}: {found[b].sum()} of {b.sum()}")


def real(colours):
    """The search itself. Every peak above TAIL_START is saved with its exposures."""
    limit = json.loads((results(colours) / "cutoff.json").read_text())["cutoff"]
    maps = load(colours)
    stack = Stack(maps)
    found = search(stack, grid(maps[0]["step"]))
    rows = []
    for orbit, s in found:
        if s < TAIL_START:
            break
        used = stack.nights(orbit)
        psi, phi = used.sum(0)
        x, y = positions(orbit, stack.mjd).T
        ra, dec = orbits.to_sky(x, y)
        rows.append(dict(score=round(s, 3), above_cutoff=s >= limit, au=round(1 / orbit[2], 1), r=round(25 - 2.5 * np.log10(psi / phi), 2),
                         chi2_old_positions=round(mismatch(orbit), 1), orbit=orbit.tolist(),
                         exposures=[dict(key=m["key"], ra=round(float(a), 6), dec=round(float(d), 6), psi=float(u[0]), phi=float(u[1]))
                                    for m, a, d, u in zip(maps, ra, dec, used) if u[1] > 0]))
    (results(colours) / "real.json").write_text(json.dumps(dict(cutoff=limit, peaks=rows), indent=1))
    print("cutoff", limit, "peaks above it", sum(r["above_cutoff"] for r in rows))
    for r in rows[:10]:
        print(r["score"], r["au"], "au r", r["r"], "exposures", len(r["exposures"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=["controls", "cutoff", "fakes", "real"])
    ap.add_argument("n", type=int, nargs="?", default=1)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--colours", choices=list(COLOURS), default="solar")
    args = ap.parse_args()
    if args.step == "controls":
        controls(args.n, args.seed, args.colours)
    elif args.step == "cutoff":
        result = cutoff(args.colours)
        (results(args.colours) / "cutoff.json").write_text(json.dumps(result, indent=1))
        print(result)
    elif args.step == "fakes":
        fakes(args.n, args.seed, args.colours)
    else:
        real(args.colours)


if __name__ == "__main__":
    main()
