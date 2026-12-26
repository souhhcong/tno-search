"""Search the maps of wide_maps.py along every bound orbit through one old position.

    one_point_stack.py controls j0250 N    N searches with every few nights displaced: no real object can add up
    one_point_stack.py cutoff j0250        the detection cutoff from all controls so far -> cutoff.json
    one_point_stack.py fakes j0250 N       recovery of N artificial objects, r 23-26, added to displaced maps
    one_point_stack.py real j0250          the search itself, against cutoff.json

The motion is free, so the search is split into squares of drift. Each needs only the part of every map
that its orbits reach. Scanning, refinement and controls work as in track_stack.py.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
import one_point
import two_point_orbits as orbits
from one_point import FAR, GM, NEAR, POSITION_SIGMA, REACH, escape
from track_stack import HALF_SPAN, SAME_TRACK, Stack, add_objects, displacements, distinct, positions, Exposure, Limits
from two_point_orbits import ARCSEC
from wide_maps import SNR_STEP

DATA = Path("data/precovery")
SLIP = 0.5             # arcsec, largest shift one grid step may cause at the ends of the data
PIXEL = 0.5            # arcsec
SQUARE = 40.0          # arcsec per year, one square of drift
FLOOR = 6.2            # scan scores kept for refinement
MOST = 20000           # starts refined per square of drift
FALSE_ALARMS = 0.01    # expected per search at the cutoff
TAIL_STARTS = 6.8, 7.0, 7.2  # control peaks above each give a cutoff, and the highest is used
LEAST = 10             # exposures an orbit must be seen on. Below that one patch of star light on one night can reach 8 sigma
THINNEST = 2           # pixels, the narrowest strip of a map worth keeping
MARGIN = 10.0          # arcsec around the orbits when cutting maps
DRIFT = 2 * SLIP / HALF_SPAN


class Maps:
    """The maps of one target on disk, cut to order."""

    def __init__(self, target):
        self.home = DATA / target.name
        self.rows = json.loads((self.home / "maps" / "summary.json").read_text())
        self.mjd = np.array([r["mjd"] for r in self.rows])
        self.seen_from = orbits.observer(self.mjd)
        psf = np.load(self.home / "psf.npz")
        self.psf = [psf[r["key"]] for r in self.rows]
        self.files = [[np.load(self.home / "maps" / f"{r['key']}_{n}.npy", mmap_mode="r") for n in ("snr", "root")] for r in self.rows]

    def cut(self, sample, displaced):
        """The part of every map that the sample orbits (6 x n) reach. displaced moves each map's sky by (x, y) arcsec."""
        out = []
        for r, seen_from, (snr, root), psf, (dx, dy) in zip(self.rows, self.seen_from, self.files, self.psf, displaced):
            x, y = orbits.predict(sample, r["mjd"], seen_from)
            west, south = r["west"] + dx, r["south"] + dy
            i0, i1 = np.clip([(x.min() - MARGIN - west) / PIXEL, (x.max() + MARGIN - west) / PIXEL + 1], 0, root.shape[1]).astype(int)
            j0, j1 = np.clip([(y.min() - MARGIN - south) / PIXEL, (y.max() + MARGIN - south) / PIXEL + 1], 0, root.shape[0]).astype(int)
            if i1 - i0 < THINNEST or j1 - j0 < THINNEST:
                continue
            seen = root[j0:j1, i0:i1] > 0
            rows, cols = np.nonzero(seen.any(1))[0], np.nonzero(seen.any(0))[0]
            if len(rows) < THINNEST or len(cols) < THINNEST:
                continue
            i0, i1, j0, j1 = i0 + cols[0], i0 + cols[-1] + 1, j0 + rows[0], j0 + rows[-1] + 1
            weight = root[j0:j1, i0:i1].astype(np.float32) * np.float32(r["root_step"])
            out.append(dict(psi=snr[j0:j1, i0:i1] * np.float32(SNR_STEP) * weight, phi=weight**2, psf=psf, west=west + i0 * PIXEL,
                            south=south + j0 * PIXEL, step=PIXEL, mjd=r["mjd"], key=r["key"], band=r["band"]))
        return out


def grid(target, square, near_orbit=None):
    """Scan jobs with drift in one square: g, gd, va, vb and the box of positions around the old sighting.
    near_orbit keeps only the steps next to one orbit."""
    t0 = (target.mjd - orbits.T_REF) / orbits.YEAR
    seen = orbits.observer(target.mjd)[0]
    reach = REACH * POSITION_SIGMA
    size = np.ceil(2 * reach / PIXEL) + 1
    va, vb = np.meshgrid(square[0] + DRIFT * np.arange(round(SQUARE / DRIFT)), square[1] + DRIFT * np.arange(round(SQUARE / DRIFT)))
    v = np.column_stack([va.ravel(), vb.ravel()])
    fastest = np.hypot(*np.maximum(np.abs(square), np.abs(np.add(square, SQUARE))))
    jobs = []
    for g in np.arange(1 / FAR, 1 / NEAR, 2 * SLIP * ARCSEC):
        if near_orbit is not None and abs(g - near_orbit[2]) > 4 * SLIP * ARCSEC:
            continue
        across = np.maximum(np.hypot(*v.T) - DRIFT / 2**.5, 0) * ARCSEC / g  # slowest motion in each step
        limit = escape(1 / g)
        if across.min() > limit:
            continue
        step = 2 * SLIP / (g / ARCSEC * HALF_SPAN + fastest * HALF_SPAN**2 / 2)
        n = int(np.ceil(2 * limit * g / step))
        for gd in (np.arange(n) - (n - 1) / 2) * 2 * limit * g / n:
            if near_orbit is not None and abs(gd - near_orbit[5]) > 2 * step:
                continue
            ok = np.hypot(across, max(abs(gd) - limit * g / n, 0) / g) <= limit
            if near_orbit is not None:
                ok &= np.abs(v - near_orbit[3:5]).max(1) < 8 * DRIFT
            if not ok.any():
                continue
            ax, ay = orbits.straight(np.zeros(1), np.zeros(1), np.array([target.mjd]), g, gd)
            start = np.array([ax[0], ay[0]]) - reach - v[ok] * t0
            jobs.append(np.column_stack([np.full(ok.sum(), g), np.full(ok.sum(), gd), v[ok], start, np.full((ok.sum(), 2), size)]))
    return np.vstack(jobs) if jobs else np.empty((0, 8))


def squares():
    n = int(np.ceil(escape(NEAR) / NEAR / ARCSEC / SQUARE))
    corners = [(i * SQUARE, j * SQUARE) for i in range(-n, n) for j in range(-n, n)]
    top = escape(NEAR) / NEAR / ARCSEC
    return [c for c in corners if np.hypot(*np.maximum(np.maximum(c, -np.add(c, SQUARE)), 0)) < top]


def limits(target):
    """The orbits searched, a little wider than the family so that a planet at its edge is not lost to noise."""
    ox, oy, oz = orbits.observer(target.mjd)[0]
    old = Exposure(west=0, south=0, step=1, t=(target.mjd - orbits.T_REF) / orbits.YEAR, ox=ox / ARCSEC, oy=oy / ARCSEC, oz=oz)
    return Limits(LEAST, NEAR / 1.01, FAR / .99, REACH * POSITION_SIGMA * 1.05, 2 * GM * 1.02**2, old)


def in_family(target, orbit):
    """Whether an orbit of one_point.draw is within reach of the old position."""
    x, y = orbits.predict(orbit, target.mjd)
    return bool(np.hypot(x[0], y[0]) <= REACH * POSITION_SIGMA)


def sample_of(jobs):
    """Corners of the boxes of some jobs, always the extreme ones, as orbits (6 x n)."""
    pick = np.unique(np.concatenate([np.linspace(0, len(jobs) - 1, 600).astype(int), *[[jobs[:, k].argmin(), jobs[:, k].argmax()] for k in range(6)]]))
    q = jobs[pick]
    ends = []
    for fx in (0, 1):
        for fy in (0, 1):
            ends.append(np.stack([q[:, 4] + fx * PIXEL * q[:, 6], q[:, 5] + fy * PIXEL * q[:, 7], q[:, 0], q[:, 2], q[:, 3], q[:, 1]]))
    return np.hstack(ends)


def prepared(target, maps, displaced):
    """Stack and jobs of every square whose orbits enough maps can see. The next is made while the caller works on this one."""
    def make(square):
        jobs = grid(target, square)
        cut = maps.cut(sample_of(jobs), displaced) if len(jobs) else []
        return (Stack(cut), jobs) if len(cut) >= LEAST else None
    with ThreadPoolExecutor(1) as ex:
        ahead = None
        for square in squares():
            now, ahead = ahead, ex.submit(make, square)
            if now and now.result():
                yield now.result()
        if ahead.result():
            yield ahead.result()


def search_square(target, stack, jobs):
    """Refined, distinct orbits of one square, strongest first."""
    best = stack.scan(jobs)
    keep = np.nonzero(best[:, 0] >= FLOOR)[0]
    keep = keep[np.argsort(-best[keep, 0])][:MOST]
    if not len(keep):
        return []
    found, scores = stack.refine(np.column_stack([best[keep, 1:], jobs[keep, 0], jobs[keep, 2:4], jobs[keep, 1]]), limits(target))
    order = np.argsort(-scores)[:6000]
    order = order[scores[order] > 0]
    return distinct(found[order], scores[order], stack.mjd) if len(order) else []


def search(target, maps, displaced):
    """All squares. Returns (orbit, score) strongest first, one per track."""
    found = []
    for stack, jobs in prepared(target, maps, displaced):
        found += search_square(target, stack, jobs)
    if not found:
        return []
    found.sort(key=lambda f: -f[1])
    found = found[:6000]
    return distinct(np.array([o for o, _ in found]), np.array([s for _, s in found]), maps.mjd)


def controls(target, n, seed):
    maps, out = Maps(target), DATA / target.name / "controls.jsonl"
    done = len(out.read_text().splitlines()) if out.exists() else 0
    for i in range(done, done + n):
        start = time.time()
        found = search(target, maps, displacements(maps.mjd, np.random.default_rng([seed, i])))
        row = dict(seed=seed, control=i, scores=[round(s, 3) for _, s in found[:500]], seconds=round(time.time() - start, 1))
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(i, "strongest", row["scores"][:3], "peaks", len(found), row["seconds"], "s", flush=True)


def cutoff(target):
    """As track_stack.cutoff, for the start of the tail that asks the most."""
    rows = [json.loads(line) for line in (DATA / target.name / "controls.jsonl").read_text().splitlines()]
    fits = {}
    for start in TAIL_STARTS:
        top = np.array([s for r in rows for s in r["scores"] if s > start])
        rate = 1 / np.mean((top**2 - start**2) / 2)
        fits[start] = round(float(np.sqrt(start**2 + 2 * np.log(len(top) / len(rows) / FALSE_ALARMS) / rate)), 3)
    result = dict(cutoff=max(fits.values()), controls=len(rows), by_tail_start=fits, strongest=sorted((r["scores"][0] for r in rows), reverse=True))
    (DATA / target.name / "cutoff.json").write_text(json.dumps(result, indent=1))
    print(result)


def fakes(target, n, seed):
    """Objects one at a time in displaced maps. Only the grid around each is scanned."""
    maps, limit = Maps(target), json.loads((DATA / target.name / "cutoff.json").read_text())["cutoff"]
    rng, rows = np.random.default_rng([seed, 1]), []
    while len(rows) < n:
        orbit, r = one_point.draw(target, 1, rng)[:, 0], float(rng.uniform(23, 26))
        if not in_family(target, orbit):
            continue
        jobs = np.vstack([grid(target, tuple(np.floor((orbit[3:5] - SQUARE / 2) / DRIFT) * DRIFT), orbit)])
        displaced = displacements(maps.mjd, rng)
        cut = add_objects(maps.cut(sample_of(jobs), displaced), [orbit], [r])
        if len(cut) < LEAST:
            rows.append(dict(r=round(r, 3), au=round(1 / orbit[2], 1), exposures=len(cut), at_truth=0.0, score=0.0, found=False))
            continue
        stack = Stack(cut)
        best = stack.scan(jobs)
        keep = np.argsort(-best[:, 0])[:400]
        found, scores = stack.refine(np.column_stack([best[keep, 1:], jobs[keep, 0], jobs[keep, 2:4], jobs[keep, 1]]), limits(target))
        apart = np.array([np.sqrt(((positions(o, stack.mjd) - positions(orbit, stack.mjd))**2).sum(1).mean()) for o in found])
        ok = apart < SAME_TRACK
        top = float(scores[ok].max()) if ok.any() else 0.0
        used = stack.nights(orbit)
        rows.append(dict(r=round(r, 3), au=round(1 / orbit[2], 1), exposures=int((used[:, 1] > 0).sum()), at_truth=round(float(used[:, 0].sum() / max(np.sqrt(used[:, 1].sum()), 1e-9)), 3),
                         score=round(top, 3), found=top >= limit))
    (DATA / target.name / "fakes.json").write_text(json.dumps(dict(seed=seed, cutoff=limit, fakes=rows)))
    r, found = np.array([f["r"] for f in rows]), np.array([f["found"] for f in rows])
    for lo in np.arange(23, 26, .25):
        b = (r >= lo) & (r < lo + .25)
        print(f"r {lo:.2f}-{lo + .25:.2f}: {found[b].sum()} of {b.sum()}")


def real(target):
    """The search itself. Every peak above the lowest tail start is saved with its exposures."""
    limit = json.loads((DATA / target.name / "cutoff.json").read_text())["cutoff"]
    maps = Maps(target)
    still = np.zeros((len(maps.mjd), 2))
    rows = []
    for orbit, s in search(target, maps, still):
        if s < TAIL_STARTS[0]:
            break
        stack = Stack(maps.cut(np.repeat(orbit[:, None], 2, 1), still))
        used = stack.nights(orbit)
        psi, phi = used.sum(0)
        ra, dec = orbits.to_sky(*positions(orbit, stack.mjd).T)
        rows.append(dict(score=round(s, 3), above_cutoff=s >= limit, au=round(1 / orbit[2], 1), r=round(25 - 2.5 * np.log10(psi / phi), 2), orbit=orbit.tolist(),
                         exposures=[dict(key=m["key"], band=m["band"], mjd=m["mjd"], ra=round(float(a), 6), dec=round(float(d), 6), psi=float(u[0]), phi=float(u[1]))
                                    for m, a, d, u in zip(stack.maps, ra, dec, used) if u[1] > 0]))
    (DATA / target.name / "real.json").write_text(json.dumps(dict(cutoff=limit, peaks=rows), indent=1))
    print("cutoff", limit, "peaks above it", sum(r["above_cutoff"] for r in rows))
    for r in rows[:10]:
        print(r["score"], r["au"], "au r", r["r"], "exposures", len(r["exposures"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["controls", "cutoff", "fakes", "real"])
    ap.add_argument("target", choices=list(one_point.TARGETS))
    ap.add_argument("n", type=int, nargs="?", default=1)
    ap.add_argument("--seed", type=int, default=20261225)
    args = ap.parse_args()
    chosen = one_point.TARGETS[args.target].use()
    if args.step in ("controls", "fakes"):
        {"controls": controls, "fakes": fakes}[args.step](chosen, args.n, args.seed)
    else:
        {"cutoff": cutoff, "real": real}[args.step](chosen)
