"""Stage 0 of docs/season-match-plan.md: would matching separate 2016 and 2017 searches find fainter objects?

    season_match_sim.py OUTPUT.json [--seed N] [--fakes N] [--area DEG2] [--trials N]

Gaussian noise on the real nights of E1. Scores of noise peaks come from the real shuffled searches of E1.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from functools import cache
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy import ndimage, optimize

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from common import orbits as O
import season_match as M

# Night and depth (median phi, zero point 25). 2016: the search's nights in tile t+01-03.
# 2017: the sixteen deepest of nineteen nights in tile t+05-01.
NIGHTS_2016 = np.array([
    (57653.06, 15.47), (57657.20, 12.24), (57661.07, 15.46), (57666.03, 6.91), (57671.00, 5.47), (57682.01, 4.15),
    (57686.02, 3.32), (57694.02, 10.94), (57701.03, 8.16), (57708.06, 8.02), (57714.05, 10.19), (57719.04, 13.94),
    (57723.12, 7.90), (57730.05, 11.39), (57740.05, 22.31), (57747.05, 14.82)])
NIGHTS_2017 = np.array([
    (58014.07, 13.70), (58036.01, 7.85), (58040.01, 6.43), (58045.01, 5.66), (58052.01, 11.60), (58057.02, 6.97),
    (58064.02, 10.46), (58071.03, 14.70), (58076.05, 16.39), (58081.05, 12.28), (58093.12, 5.99), (58099.11, 8.17),
    (58107.09, 16.58), (58117.05, 7.14), (58125.05, 13.88), (58133.05, 9.76)])
FIELD = 7.872, -43.010
REF = 57702.
SEED_FLOOR, HALF_FLOOR, OTHER_FLOOR = 5.5, 4.5, 4.
RATE = 5.           # false alarms per square degree
SAME_ORBIT = 3.     # RMS pixels from the true path
MAGNITUDES = 24.6, 26.6
SEASONS = (0, 16), (16, 32)
FINE = 2
SIZE = 4096


class Sky(ct.Structure):
    _fields_ = [("noise", ct.c_void_p), ("size", ct.c_int), ("nights", ct.c_int), ("first", ct.c_int), ("fine", ct.c_float),
                *((k, ct.c_void_p) for k in ("shift", "offset", "amplitude", "source", "weight")), ("var", ct.c_float), ("limits", ct.c_void_p),
                ("maps", ct.c_void_p), ("side", ct.c_int), ("cap", ct.c_float)]


@cache
def library():
    source = Path(__file__).with_suffix(".c")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/"sim.so"
        subprocess.run([os.getenv("CC", "cc"), "-O3", "-ffast-math", "-shared", "-fPIC", str(source), "-o", str(path), "-lm"],
                       check=True)
        lib = ct.CDLL(str(path))
    p, i = ct.c_void_p, ct.c_int
    lib.nights.argtypes, lib.nights.restype = [p]*4, None
    for name, args in dict(score=[p, p, i, i], climb=[p, p, i, i, p, i], search=[p, p, i, i, p, p]).items():
        getattr(lib, name).argtypes, getattr(lib, name).restype = args, ct.c_float
    return lib


def noise_map(rng):
    image = ndimage.gaussian_filter(rng.standard_normal((SIZE, SIZE), np.float32), FINE*np.sqrt(M.PSF_VAR/2), mode="wrap")
    return image/image.std()


class Patch:
    """The sky of all nights around one reference orbit: noise and at most one source."""

    def __init__(self, noise, orbit, phi, rng):
        self.J, self.box, self.phi = orbit.J, orbit.box, phi
        self.arrays = dict(offset=rng.uniform(0, SIZE, (32, 2)).astype(np.float32), amplitude=np.zeros(32, np.float32),
                           source=np.zeros((32, 2), np.float32), weight=np.sqrt(phi).astype(np.float32))
        self.noise, self.real = noise, (None, 0, 0.)
        self.use(np.eye(6))

    def use(self, transform):
        """Measure orbit steps in the unit coordinates of `transform`."""
        self.arrays["shift"] = np.ascontiguousarray(self.J @ transform, np.float32)
        self.arrays["limits"] = np.ascontiguousarray(np.c_[transform[[2, 5]], self.box], np.float32)
        self.sky = Sky(self.noise.ctypes.data, SIZE, 32, 16, FINE, *(self.arrays[k].ctypes.data for k in
                       ("shift", "offset", "amplitude", "source", "weight")), M.PSF_VAR,
                       self.arrays["limits"].ctypes.data, *self.real)

    def nights(self, u):
        """psi and phi of every night along an orbit."""
        u, psi, phi = np.ascontiguousarray(u, np.float32), np.empty(32, np.float32), np.empty(32, np.float32)
        library().nights(ct.byref(self.sky), u.ctypes.data, psi.ctypes.data, phi.ctypes.data)
        return psi, phi

    def path(self, u):
        return self.arrays["shift"] @ np.asarray(u, np.float32)

    def score(self, u, nights=(0, 32)):
        u = np.ascontiguousarray(u, np.float32)
        return library().score(ct.byref(self.sky), u.ctypes.data, *nights)

    def climb(self, u, nights, directions):
        u = np.array(u, np.float32)
        directions = np.ascontiguousarray(directions, np.float32)
        return library().climb(ct.byref(self.sky), u.ctypes.data, *nights, directions.ctypes.data, len(directions)), u

    def search(self, trials, keep, directions):
        trials, directions = (np.ascontiguousarray(a, np.float32) for a in (trials, directions))
        best = np.empty(6, np.float32)
        return library().search(ct.byref(self.sky), trials.ctypes.data, len(trials), keep, directions.ctypes.data,
                                best.ctypes.data), best

    def blind(self, u, nights):
        """Would the separate search of this season list the peak?"""
        middle = sum(nights)//2
        halves = [self.score(u, half) for half in ((nights[0], middle), (middle, nights[1]))]
        return self.score(u, nights) >= SEED_FLOOR and max(halves) >= HALF_FLOOR


def unit_steps(matrix):
    """Directions [six, six] along which the score falls alike, for this precision matrix in unit coordinates."""
    values, axes = np.linalg.eigh(matrix)
    return (axes/np.sqrt(np.maximum(values, 1e-2))).T


class Orbit:
    """A reference orbit, its derivatives and its limits."""

    def __init__(self, fake, times, seen):
        self.r0, self.v0 = np.array(fake["r0_au"]), np.array(fake["v0_au_d"])
        self.J = M.jacobian(self.r0, self.v0, REF, times, seen)
        distance = np.linalg.norm(self.r0)
        self.box = np.array([np.array(M.AU_RANGE)-distance, M.radial_limits(self.r0, self.v0)])

    def transform(self, phi, season, score):
        nights = slice(*SEASONS[season])
        return M.spread(self.J[nights], phi[nights], score)

    def season_steps(self, phi, season, transform):
        """Climbing directions of one season's own search, which holds the distance fixed in time."""
        nights = slice(*SEASONS[season])
        P = M.precision(self.J[nights], phi[nights], 5.)[:5, :5]
        scale = M.SCALE[:5]
        values, axes = np.linalg.eigh(P*scale*scale[:, None])
        steps = np.zeros((5, 6))
        steps[:, :5] = (scale[:, None]*axes/np.sqrt(values)).T
        return steps @ np.linalg.inv(transform).T


def follow(patch, orbit, season, start, score, normals, keep):
    """Best orbit over both seasons, starting from a peak of one season at `start`, in orbit steps."""
    T = orbit.transform(patch.phi, season, score)
    patch.use(T)
    centre = np.linalg.solve(T, start)
    u = M.cloud(T, orbit.box-start[[2, 5], None], normals) + centre
    steps = unit_steps(T.T @ M.precision(orbit.J, patch.phi, 5.) @ T)
    total, best = patch.search(u, keep, steps)
    other = SEASONS[1-season]
    return dict(total=total, orbit=T @ best, other=patch.score(best, other), path=patch.path(best), nights=patch.nights(best),
                other_blind=patch.blind(patch.climb(best, other, orbit.season_steps(patch.phi, 1-season, T))[1], other))


def season_peak(patch, orbit, season):
    """Climb to the season's own peak next to the reference orbit."""
    T = orbit.transform(patch.phi, season, 5.)
    patch.use(T)
    nights = SEASONS[season]
    score, u = patch.climb(np.zeros(6), nights, orbit.season_steps(patch.phi, season, T))
    return score, T @ u, patch.blind(u, nights)


def noise_seed(noise, orbit, phi, season, score, normals, keep, rng):
    """A noise peak of this score in one season, followed into the other."""
    patch = Patch(noise, orbit, phi, rng)
    level, start, _ = season_peak(patch, orbit, season)
    nights = slice(*SEASONS[season])
    # Raising a local maximum by a source on top of it leaves it a local maximum.
    share = np.sqrt(phi[nights]/phi[nights].sum())
    patch.arrays["amplitude"][nights] = (score-level)*share
    patch.arrays["source"][:] = orbit.J @ start
    return follow(patch, orbit, season, start, score, normals, keep)


def fake_object(noise, orbit, phi, fake, normals, keep, rng):
    """One object in both seasons, and what each search makes of it."""
    patch = Patch(noise, orbit, phi, rng)
    turn = np.sin(rng.uniform(0, 2*np.pi, 32))
    patch.arrays["amplitude"][:] = 10**(-.4*(fake["mag_r"]-25+.5*fake["rot_amp"]*turn))*np.sqrt(phi)
    out = dict(mag=fake["mag_r"], alone=0., pairs=[])
    for season in (0, 1):
        score, start, blind = season_peak(patch, orbit, season)
        if season == 0 and blind:
            out["alone"] = score
        if blind:
            pair = follow(patch, orbit, season, start, score, normals, keep)
            miss = np.sqrt(np.mean(np.sum(pair["path"]**2, 1)))
            if pair["other"] >= OTHER_FLOOR and miss < SAME_ORBIT:
                out["pairs"].append((season, pair["total"], bool(pair["other_blind"])))
    return out


def stays(known, rng):
    """Which objects, placed at random in the field's tiles in 2016, are inside its tiles again in 2017."""
    tiles = json.loads(Path("data/common/field_runs/e1/layout.json").read_text())
    centres = np.array([((t["ra"]-FIELD[0])*np.cos(np.radians(FIELD[1])), t["dec"]-FIELD[1]) for t in tiles])*3600
    start = centres[rng.integers(len(centres), size=len(known))] + rng.uniform(-300, 300, (len(known), 2))
    times = np.array([NIGHTS_2016[:, 0].mean(), NIGHTS_2017[:, 0].mean()])
    r0, v0 = (np.array([getattr(o, k) for _, o in known]) for k in ("r0", "v0"))
    xy = M.positions(r0, v0, REF, times, O.observer_ephemeris(times)[0], O.basis(*FIELD))*M.PIX
    end = start + xy[:, 1] - xy[:, 0]
    return (np.abs(end[:, None]-centres).max(2) <= 300).any(1)


def best_pair(pairs, method):
    keep = dict(match=lambda s, b: True, from_2016=lambda s, b: s == 0, both=lambda s, b: b)[method]
    return max((total for season, total, blind in pairs if keep(season, blind)), default=0.)


def cutoff(scores, area):
    """Score that noise passes RATE times per square degree."""
    ranked = np.sort(scores)[::-1]
    count = RATE*area
    if len(ranked) <= count:
        return 0.  # the floors alone already keep noise below the rate
    return float(ranked[int(count)])


def depth(mags, found):
    """Magnitude where half are found, from a logistic fit with a free ceiling."""
    def loss(p):
        chance = np.clip(p[2]/(1+np.exp(np.clip((mags-p[0])/p[1], -50, 50))), 1e-6, 1-1e-6)
        return -np.sum(np.where(found, np.log(chance), np.log(1-chance)))
    fit = optimize.minimize(loss, (25.6, .15, .98), method="L-BFGS-B", bounds=((23, 28), (.03, 1), (.5, 1)))
    a, b, c = fit.x
    return a + b*np.log(max(2*c-1, 1e-6))  # where the curve crosses one half


def e1_shuffles():
    files = sorted(Path("work/near-field/field2").glob("*_clean.json"))
    samples = [json.loads(f.read_text())["sample"] for f in files]
    scores = [s for x in samples for run in x["controls"] for s in run]
    from metrics import BOX_AREA_DEG2
    return np.array(scores), sum(x["covered"]*x["controls_run"] for x in samples)*BOX_AREA_DEG2


def summarize(fakes, noise, area, alone_cutoff, rng, repeats=400):
    mags = np.array([f["mag"] for f in fakes])
    values = {m: np.array([best_pair(f["pairs"], m) for f in fakes]) for m in ("match", "from_2016", "both")}
    alone = np.array([f["alone"] for f in fakes])
    controls = {m: np.array([best_pair([n], m) for n in noise]) for m in values}

    def measure(fake, control):
        found = dict(alone=alone[fake] >= alone_cutoff)
        cuts = dict(alone=alone_cutoff)
        for m in values:
            c = controls[m][control]
            cuts[m] = cutoff(c[c > 0], area)
            found[m] = (values[m][fake] > 0) & (values[m][fake] >= cuts[m])
        return cuts, found, {m: depth(mags[fake], f) for m, f in found.items()}

    everything = np.arange(len(fakes)), np.arange(len(noise))
    cuts, found, depths = measure(*everything)
    gains = {m: [] for m in values}
    for _ in range(repeats):
        d = measure(rng.integers(len(fakes), size=len(fakes)), rng.integers(len(noise), size=len(noise)))[2]
        for m in values:
            gains[m].append(d[m]-d["alone"])
    return dict(cutoffs=cuts, depth=depths, found={m: int(f.sum()) for m, f in found.items()},
                gained={m: int((found[m] & ~found["alone"]).sum()) for m in values},
                lost={m: int((~found[m] & found["alone"]).sum()) for m in values},
                gain={m: [depths[m]-depths["alone"], *np.percentile(g, [2.5, 97.5])] for m, g in gains.items()})


def orbits(n, seed):
    times = np.r_[NIGHTS_2016[:, 0], NIGHTS_2017[:, 0]]
    seen = O.observer_ephemeris(times)[0]
    fakes = O.draw_population(n=n, seed=seed, field_ra=FIELD[0], field_dec=FIELD[1], mjd_ref=REF, exp_keys=["x"],
                              mjds=np.array([REF]), bands=["r"], mag_range=MAGNITUDES, dist_range=(130., 180.),
                              color_mode="kbo", orbit_mode="gravity")["fakes"]
    return [(f, Orbit(f, times, seen)) for f in fakes]


def bank_ratio(known, phi):
    """How many more orbits the 2017 search tries than the 2016 search."""
    size = [np.median([np.sqrt(np.linalg.det(M._scaled(M.precision(o.J[slice(*s)], phi[slice(*s)], 1.))[:5, :5]))
                       for _, o in known]) for s in SEASONS]
    return float(size[1]/size[0])


def run(seed, n_fakes, area, trials, keep=40, workers=8):
    from search_near import tail_cutoff
    started = time.monotonic()
    phi = np.r_[NIGHTS_2016[:, 1], NIGHTS_2017[:, 1]]
    streams = np.random.SeedSequence(seed).spawn(4)
    noise = noise_map(np.random.default_rng(streams[0]))
    shuffled, shuffled_area = e1_shuffles()
    known = orbits(500, seed+1)
    normals = np.random.default_rng(streams[0].spawn(1)[0]).standard_normal((trials, 6))
    ratio = bank_ratio(known, phi)
    rng = np.random.default_rng(streams[1])
    per_season = [int(len(shuffled)/shuffled_area*area*r) for r in (1., ratio)]
    jobs = [(season, float(s), known[rng.integers(len(known))][1]) for season, n in enumerate(per_season)
            for s in rng.choice(shuffled, n)]
    with ThreadPoolExecutor(workers) as pool:
        found = list(pool.map(lambda q: noise_seed(noise, q[0][2], phi, q[0][0], q[0][1], normals, keep,
                                                   np.random.default_rng(q[1])), zip(jobs, streams[2].spawn(len(jobs)))))
        injected = orbits(n_fakes, seed+2)
        fakes = list(pool.map(lambda q: fake_object(noise, q[0][1], phi, q[0][0], normals, keep, np.random.default_rng(q[1])),
                              zip(injected, streams[3].spawn(n_fakes))))
    inside = stays(injected, rng)
    for fake, both in zip(fakes, inside):
        fake["pairs"] = fake["pairs"] if both else []
    # A pair listed by both searches is one false alarm, counted from 2016.
    controls = [(season, p["total"], bool(p["other_blind"])) for (season, *_), p in zip(jobs, found)
                if p["other"] >= OTHER_FLOOR and not (season == 1 and p["other_blind"])]
    result = summarize(fakes, controls, area, tail_cutoff(shuffled.tolist(), shuffled_area, RATE), rng)
    return dict(seed=seed, fakes=n_fakes, area=area, trials=trials, bank_ratio=ratio, noise_seeds=per_season,
                noise_pairs=len(controls), left_field=int((~inside).sum()), **result, seconds=time.monotonic()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--fakes", type=int, default=400)
    parser.add_argument("--area", type=float, default=.2)
    parser.add_argument("--trials", type=int, default=20_000)
    args = parser.parse_args()
    result = run(args.seed, args.fakes, args.area, args.trials)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(result, out, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
