"""season_match.Matcher.follow for many peaks at once on the GPU. season_match.c is the reference for its results."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from functools import cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from common import orbits as O
import season_match as M

BATCH, MOST_BYTES = 128, 2**30  # peaks, and map windows, sent to the GPU at once
# Windows span WIDER times the reach of SAMPLE trial orbits, and MARGIN pixels. With 24 pixels and 1.3 times, joint scores were 0.1 too low
# on average, because orbits left the windows. With these they agree with season_match.c to 0.004.
MARGIN, WIDER, SAMPLE = 60, 2., 1024


class Setup(ct.Structure):
    _fields_ = [(k, ct.c_float) for k in "gm light scale nearest farthest left low".split()] + [("trials", ct.c_int32), ("keep", ct.c_int32)]


@cache
def library():
    source = Path(__file__)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"match.dylib"
        subprocess.run(["cc", "-O3", "-fobjc-arc", "-dynamiclib", "-framework", "Metal", "-framework", "Foundation",
                        str(source.with_suffix(".m")), "-o", str(path)], check=True)
        lib = ct.CDLL(str(path))
    p, n = ct.c_void_p, ct.c_long
    lib.setup.argtypes = [ct.c_char_p]
    lib.match.argtypes = [p, p, n, p, n, p, n, p, n, p, n, p, p, p]
    lib.probe.argtypes, lib.probe.restype = [p, p, n, n, p, n, p], None
    code = lib.setup(source.with_suffix(".metal").read_bytes())
    if code:
        raise RuntimeError(f"the season matcher's Metal code did not build ({code})")
    return lib


class Peaks:
    """The orbits of a batch of peaks. jobs: (Matcher, season, peak), all on the same field and nights."""

    def __init__(self, jobs):
        self.jobs, self.m = jobs, jobs[0][0]
        m, n = self.m, len(jobs)
        self.season = np.array([s for _, s, _ in jobs])
        self.score = np.array([p["score"] for *_, p in jobs])
        track = np.array([p["path"] for *_, p in jobs], float)
        self.own = np.zeros((n, len(m.mjd)), bool)
        for s, nights in enumerate(m.seasons):
            self.own[np.ix_(self.season == s, nights)] = True
        self.dt = m.mjd - np.array([m.mjd[nights].mean() for nights in m.seasons])[self.season][:, None]
        towards = np.c_[track.mean(1)*M.PIX/O.ARC, np.ones(n)] @ m.frame
        a, d = np.arctan2(towards[:, 1], towards[:, 0]), np.arcsin(towards[:, 2]/np.linalg.norm(towards, axis=1))
        u = np.stack((np.cos(d)*np.cos(a), np.cos(d)*np.sin(a), np.sin(d)), 1)
        e = np.stack((-np.sin(a), np.cos(a), np.zeros(n)), 1)
        self.ray = np.stack((e, np.cross(u, e), u), 1)
        self.turn = m.frame @ self.ray.transpose(0, 2, 1)
        self.seen = m.seen @ self.ray.transpose(0, 2, 1)
        self.maps = [(ct.c_void_p*(n*len(m.mjd)))(*[q for job, *_ in jobs for q in getattr(job, name)]) for name in ("sn", "root")]
        self.orbit = np.zeros((n, 6))
        self.orbit[:, 2] = 1/np.array([p["dist"] for *_, p in jobs])
        self.fit(track)

    def paths(self, orbit):
        """Map pixels [peak, night, (east, north)] from the field centre."""
        head = np.c_[orbit[:, :2], np.ones(len(orbit))][:, None]
        z, speed = orbit[:, 2, None], orbit[:, None, 3:]
        pull = M.SUN_AND_PLANETS*(z[:, 0]/np.linalg.norm(head[:, 0], axis=1))[:, None]**3
        seen, t = z[..., None]*self.seen, self.dt
        for again in (True, False):
            p = head*(1-.5*pull*t*t)[..., None] + speed*t[..., None] - seen
            if again:
                t = self.dt - np.sqrt(np.einsum("nki,nki->nk", p, p))/(z*self.m.light)
        p = p @ self.turn.transpose(0, 2, 1)
        return p[..., :2]/p[..., 2:]*(O.ARC/M.PIX)

    def jacobian(self, orbit):
        return np.stack([(self.paths(orbit+d)-self.paths(orbit-d))/(2*s) for s, d in zip(M.STEP, np.diag(M.STEP))], -1)

    def fit(self, track):
        n = len(track)
        for _ in range(3):
            J = self.jacobian(self.orbit)[self.own].reshape(n, -1, 6)[..., :5]*M.LOOSE[:5]
            left = (track-self.paths(self.orbit)[self.own].reshape(track.shape)).reshape(n, -1)
            self.orbit[:, :5] += np.linalg.solve(J.transpose(0, 2, 1) @ J, np.einsum("nki,nk->ni", J, left)[..., None])[..., 0]*M.LOOSE[:5]

    def look(self, paths):
        """psi and phi [peak, night] at these places."""
        m = self.m
        at = np.ascontiguousarray(paths*[-1, 1] + [(m.width-1)/2, (m.height-1)/2])
        out = np.empty_like(at)
        library().probe(*self.maps, m.width, m.height, at.ctypes.data, at.shape[0]*at.shape[1], out.ctypes.data)
        return out[..., 0]*out[..., 1], out[..., 1]**2

    def prepare(self, normals):
        """Everything the GPU needs, as in Matcher.follow."""
        n, m = len(self.jobs), self.m
        base = self.paths(self.orbit)
        phi = self.look(base)[1]
        J = self.jacobian(self.orbit)

        def precision(weight, score):
            share = weight/weight.sum(1, keepdims=True)
            return (score**2/M.PSF_VAR)[:, None, None]*np.einsum("nk,nkai,nkaj->nij", share, J, J)

        here = np.where(self.own, phi, 0)
        if not here.any(1).all():
            raise ValueError("a peak has no data in its own season")
        five = np.full(n, 5.)
        values, axes = np.linalg.eigh(precision(here, self.score/2.)*M.LOOSE*M.LOOSE[:, None] + np.eye(6))
        cloud = M.LOOSE[:, None]*axes/np.sqrt(values)[:, None]
        alone = np.zeros((n, 6, 6))
        inside = precision(here, five)[:, :5, :5]*M.LOOSE[:5]*M.LOOSE[:5, None]
        values, axes = np.linalg.eigh(inside)
        alone[:, :5, :5] = (axes/np.sqrt(np.maximum(values, 1e-2))[:, None]).transpose(0, 2, 1)*M.LOOSE[:5]
        middle = np.array([np.median(p[o]) for p, o in zip(phi, self.own)])
        both = precision(np.where(phi > 0, phi, middle[:, None]), five)
        T = cloud.transpose(0, 2, 1) @ both @ cloud
        values, axes = np.linalg.eigh(T)
        both = (axes/np.sqrt(np.maximum(values, 1e-2))[:, None]).transpose(0, 2, 1) @ cloud.transpose(0, 2, 1)

        steps = normals[:SAMPLE] @ cloud.transpose(0, 2, 1)
        orbits = self.orbit[:, None] + steps
        z = np.maximum(orbits[..., 2], 1e-9)
        bound = (np.square(orbits[..., 3:]).sum(-1) <= 2*M.SUN_AND_PLANETS*z**3) & (z*M.AU_RANGE[0] < 1.01) & (z*M.AU_RANGE[1] > .99)
        shift = np.where(bound[..., None], steps, 0) @ J.reshape(n, -1, 6).transpose(0, 2, 1)
        low, high = (f(1).reshape(n, -1, 2)*WIDER + sign*MARGIN for f, sign in ((shift.min, -1), (shift.max, 1)))
        centre = [(m.width-1)/2, (m.height-1)/2]
        x0, x1 = centre[0]-base[..., 0]-high[..., 0], centre[0]-base[..., 0]-low[..., 0]
        y0, y1 = centre[1]+base[..., 1]+low[..., 1], centre[1]+base[..., 1]+high[..., 1]
        box = np.zeros((n, len(m.mjd), 5), np.int64)
        for k, (a, b, size) in enumerate(((x0, x1, m.width), (y0, y1, m.height))):
            a, b = (np.clip(np.floor(q/2).astype(int)*2+more, 0, size) for q, more in ((a, 0), (b, 2)))
            box[..., k], box[..., k+2] = np.minimum(a, size-2), np.maximum(b-a, 2)
        sizes = (box[..., 2]*box[..., 3]*5//4).ravel()
        ends = np.cumsum(sizes)
        if ends[-1] > MOST_BYTES:
            raise OverflowError("the map windows of this batch are too large")
        box[..., 4] = (ends-sizes).reshape(n, -1)
        box = np.ascontiguousarray(box, np.int32)
        floats = np.concatenate([a.reshape(n, -1) for a in (self.orbit, self.turn, cloud, alone, both, self.dt, self.seen)], 1)
        season = np.array([(s[0], s[-1]+1) for s in m.seasons])[self.season]
        return self, np.ascontiguousarray(floats, np.float32), np.ascontiguousarray(np.c_[season, box.reshape(n, -1)], np.int32), box, int(ends[-1])


def prepared(jobs, normals):
    """Batches ready for the GPU. Peaks with few nights need large windows, so a batch may have to be split."""
    try:
        return [Peaks(jobs).prepare(normals)]
    except OverflowError:
        if len(jobs) == 1:
            raise
        half = len(jobs)//2
        return prepared(jobs[:half], normals) + prepared(jobs[half:], normals)


def follow(jobs, normals, keep=40):
    """As Matcher.follow for each (matcher, season, peak), yielded in the order of `jobs`."""
    trials = np.ascontiguousarray(normals, np.float32)
    lib = library()

    def finish(ready):
        peaks, floats, ints, box, size = ready
        m, n = peaks.m, len(peaks.jobs)
        setup = Setup(M.SUN_AND_PLANETS, m.light, O.ARC/M.PIX, *M.AU_RANGE, (m.width-1)/2, (m.height-1)/2, len(trials), keep)
        start, climbed = np.empty((n, 7), np.float32), np.empty((n, keep, 7), np.float32)
        code = lib.match(*peaks.maps, m.width, box.ctypes.data, size, floats.ctypes.data, floats.shape[1], ints.ctypes.data, ints.shape[1],
                         trials.ctypes.data, n, ct.byref(setup), start.ctypes.data, climbed.ctypes.data)
        if code:
            raise RuntimeError(f"Metal season matching failed ({code})")
        best = climbed[np.arange(n), climbed[..., 6].argmax(1)].astype(float)
        paths = peaks.paths(best[:, :6])
        psi, phi = peaks.look(paths)
        for i in range(n):
            if best[i, 6] < -1e29:  # no trial orbit is allowed or has data
                yield dict(total=0., alone=float(start[i, 6]), other=0., path=paths[i], psi=0*psi[i], phi=0*phi[i], orbit=best[i, :6])
                continue
            there = ~peaks.own[i]
            other = psi[i, there].sum()/np.sqrt(phi[i, there].sum()) if phi[i, there].any() else 0.
            yield dict(total=float(psi[i].sum()/np.sqrt(phi[i].sum())), alone=float(start[i, 6]), other=float(other), path=paths[i],
                       psi=psi[i], phi=phi[i], orbit=best[i, :6])

    parts = [jobs[i:i+BATCH] for i in range(0, len(jobs), BATCH)]
    with ThreadPoolExecutor(3) as pool:
        waiting = [pool.submit(prepared, part, normals) for part in parts[:4]]
        for i in range(len(parts)):
            ready = waiting.pop(0).result()
            if i+4 < len(parts):
                waiting.append(pool.submit(prepared, parts[i+4], normals))
            for batch in ready:
                yield from finish(batch)
