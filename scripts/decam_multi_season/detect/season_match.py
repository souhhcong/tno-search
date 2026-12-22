"""Bound orbits that a peak of one season allows, for matching it with another season."""
import ctypes as ct
from functools import cache
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.stats import chi2

from common import orbits as O

PIX = .5            # arcsec
PSF_VAR = 2 * (1.6 / 2.3548 / PIX)**2  # px², of a point source in the matched-filter maps
SUN_AND_PLANETS = O.MU * sum(O.PULLS.values())
AU_RANGE = 125., 190.
STEPS = np.array([1e-5, 1e-5, .05, 1e-7, 1e-7, 1e-6])  # AU and AU/day, for the numerical derivatives


def positions(r0, v0, ref, mjd, seen, frame):
    """Tangent-plane pixels [orbit, night, axis]. r0, v0 [orbit, 3]: barycentric AU and AU/day at ref. seen: observer."""
    pull = -SUN_AND_PLANETS * r0 / np.linalg.norm(r0, axis=1)[:, None]**3
    out = np.empty((len(r0), len(mjd), 2))
    for k, t in enumerate(mjd):
        dt = np.full(len(r0), t - ref)
        for _ in range(3):  # light travel time
            p = r0 + v0*dt[:, None] + .5*pull*dt[:, None]**2 - seen[k]
            dt = t - ref - np.linalg.norm(p, axis=1)/O.CL
        q = p @ frame.T
        out[:, k] = q[:, :2]/q[:, 2:]*O.ARC/PIX
    return out


def jacobian(r0, v0, ref, mjd, seen):
    """Shift in pixels [night, axis, parameter] per unit of (east, north, distance, and the three speeds)."""
    ray = r0/np.linalg.norm(r0)
    frame = O.basis(np.degrees(np.arctan2(ray[1], ray[0])), np.degrees(np.arcsin(ray[2])))
    r = np.repeat(r0[None], 12, 0)
    v = np.repeat(v0[None], 12, 0)
    for i in range(3):
        for sign, row in ((1, 2*i), (-1, 2*i+1)):
            r[row] += sign*STEPS[i]*frame[i]
            v[row+6] += sign*STEPS[i+3]*frame[i]
    xy = positions(r, v, ref, mjd, seen, frame)
    return ((xy[::2] - xy[1::2])/(2*STEPS[:, None, None])).transpose(1, 2, 0)


def precision(J, weight, score):
    """Inverse covariance of the orbit of a peak with this score, from nights of relative weight `weight`."""
    share = weight/weight.sum()
    return score**2/PSF_VAR*np.einsum("k,kai,kaj->ij", share, J, J)


def radial_limits(r0, v0):
    """Bound range of the line-of-sight speed, in AU/day, as steps from the present one."""
    ray = r0/np.linalg.norm(r0)
    now = v0 @ ray
    side2 = v0 @ v0 - now**2
    most = np.sqrt(max(2*SUN_AND_PLANETS/np.linalg.norm(r0) - side2, 0.))
    return -most-now, most-now


def spread(J, weight, score, widen=2.):
    """Matrix from unit normal numbers to orbit steps allowed by one season, `widen` times its errors."""
    prior = np.diag(1/np.array([1., 1., 25., 1e-3, 1e-3, 1e-3])**2)  # loose, except where one season says little
    values, axes = np.linalg.eigh(_scaled(precision(J, weight, score)/widen**2 + prior))
    return SCALE[:, None]*axes/np.sqrt(values)


SCALE = np.array([1e-4, 1e-4, 1., 1e-6, 1e-6, 1e-4])


def _scaled(matrix):
    return matrix*SCALE*SCALE[:, None]


def cloud(transform, box, normals):
    """The orbits allowed by the season among `normals` [n, 6], in the unit coordinates of `transform`.

    box: lowest and highest step in distance, then in line-of-sight speed."""
    step = normals @ transform[[2, 5]].T
    inside = ((step >= box[:, 0]) & (step <= box[:, 1])).all(1)
    if inside.sum() < len(normals)/50:
        raise ValueError("almost no bound orbit is allowed")
    return normals[inside]


class FieldMaps:
    """Masked nightly maps of a whole field around its tangent point, small enough to keep: 1.25 bytes per pixel and night.

    sn.npy: psi/sqrt(phi) of [night, row, column] as 128 + SN_STEPS times the value, held within ±4 sigma. 0: no data.
    root.npy: sqrt(phi) of every second pixel in steps of 1/ROOT_STEPS. Columns run east to west, rows south to north.
    """

    SN_STEPS, ROOT_STEPS, MOST = 31, 32, 4.

    def __init__(self, folder, mode="r"):
        self.sn, self.root = (np.load(folder/f"{name}.npy", mmap_mode=mode) for name in ("sn", "root"))
        self.mjd = np.load(folder/"mjd.npy")

    @classmethod
    def create(cls, folder, mjd, size):
        """size: (columns, rows), multiples of four."""
        folder.mkdir()
        width, height = (int(n)//4*4 for n in size)
        np.lib.format.open_memmap(folder/"sn.npy", "w+", np.uint8, (len(mjd), height, width))
        np.lib.format.open_memmap(folder/"root.npy", "w+", np.uint8, (len(mjd), height//2, width//2))
        np.save(folder/"mjd.npy", mjd)
        return cls(folder, "r+")

    def save(self, layer, window, dims, reach=1200):
        """Copy the maps within `reach` pixels of a tile's centre. window and dims: the tile in its own field grid."""
        x0, x1, y0, y1 = window
        _, height, width = self.sn.shape
        left, low = (dims[0]-width)//2, (dims[1]-height)//2  # both grids are centred on the same corner between pixels
        cx, cy = ((x0+x1)//2-left)//2*2, ((y0+y1)//2-low)//2*2
        a, b = max(0, cx-reach, x0-left), min(width, cx+reach, x1-left)
        c, d = max(0, cy-reach, y0-low), min(height, cy+reach, y1-low)
        a, b, c, d = a+a % 2, b//2*2, c+c % 2, d//2*2
        rows, columns = slice(c+low-y0, d+low-y0), slice(a+left-x0, b+left-x0)
        psi, phi = layer.psi.block(rows, columns), layer.phi.block(rows, columns)
        seen = phi > 0
        root = np.sqrt(np.where(seen, phi, 0))
        sn = np.divide(psi, root, out=np.zeros_like(psi), where=seen)
        self.sn[:, c:d, a:b] = np.where(seen, 128+np.rint(np.clip(sn, -self.MOST, self.MOST)*self.SN_STEPS), 0)
        coarse = np.maximum(np.maximum(root[:, ::2, ::2], root[:, 1::2, ::2]), np.maximum(root[:, ::2, 1::2], root[:, 1::2, 1::2]))
        self.root[:, c//2:d//2, a//2:b//2] = np.rint(np.minimum(coarse*self.ROOT_STEPS, 255))


class Match(ct.Structure):
    """Match in season_match.c."""

    _fields_ = [(k, ct.c_void_p) for k in ("sn", "root", "times", "seen")] + [
        (k, ct.c_int) for k in ("nights", "width", "height")] + [(k, ct.c_double) for k in ("ref", "gm", "light", "scale")] + [
        ("frame", ct.c_double*9), ("ray", ct.c_double*9), ("start", ct.c_double*6), ("steps", ct.c_double*36), ("near", ct.c_double),
        ("far", ct.c_double), ("first", ct.c_int), ("last", ct.c_int)]


@cache
def library():
    source = Path(__file__).with_suffix(".c")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/"match.so"
        subprocess.run([os.getenv("CC", "cc"), "-O3", "-ffast-math", "-shared", "-fPIC", str(source), "-o", str(path), "-lm"],
                       check=True)
        lib = ct.CDLL(str(path))
    p, i = ct.c_void_p, ct.c_int
    lib.path.argtypes, lib.path.restype = [p, p, p], None
    lib.nights.argtypes, lib.nights.restype = [p, p, p, p], None
    lib.climb.argtypes, lib.climb.restype = [p]*3, ct.c_double
    lib.search.argtypes, lib.search.restype = [p, p, i, i, p, p], ct.c_double
    return lib


STEP = np.array([1e-6, 1e-6, 1e-5, 1e-8, 1e-8, 1e-7])  # of the six orbit numbers, for numerical derivatives
LOOSE = np.array([1e-2, 1e-2, 1e-3, 1e-5, 1e-5, 7e-6])  # prior errors, wide except for the line-of-sight speed


class Matcher:
    """Follow peaks of one season into another over the maps of a field.

    An orbit is six numbers in the frame of the peak's own direction, at the middle of its season: east/z, north/z, 1/z in 1/AU,
    and the three speeds over z per day. Small changes of these move the paths almost evenly.
    """

    def __init__(self, maps, centre, orders=None):
        """maps: the FieldMaps of both seasons. orders: which map stands in for each night, per season."""
        from common import orbits as O

        self.maps, self.frame = maps, O.basis(*centre)
        self.mjd = np.concatenate([m.mjd for m in maps])
        self.seasons = np.split(np.arange(len(self.mjd)), [len(maps[0].mjd)])
        self.seen = np.ascontiguousarray(O.observer_ephemeris(self.mjd)[0], float)
        self.light = O.CL
        shape = {m.sn.shape[1:] for m in maps}
        if len(shape) != 1:
            raise ValueError("the seasons need the same field grid")
        self.height, self.width = shape.pop()
        self.reorder(orders or [np.arange(len(m.mjd)) for m in maps])

    def reorder(self, orders):
        """Shuffle the nights within each season."""
        self.sn, self.root = ((ct.c_void_p*len(self.mjd))(*[getattr(m, name)[k].ctypes.data for m, order in zip(self.maps, orders) for k in order])
                              for name in ("sn", "root"))
        return self

    def problem(self, ray, ref, start=np.zeros(6), steps=np.eye(6)):
        q = Match(ct.cast(self.sn, ct.c_void_p), ct.cast(self.root, ct.c_void_p), self.mjd.ctypes.data, self.seen.ctypes.data,
                  len(self.mjd), self.width, self.height, ref, SUN_AND_PLANETS, self.light, 180*3600/np.pi/PIX)
        q.frame[:], q.ray[:] = self.frame.ravel(), ray.ravel()
        q.start[:], q.steps[:] = start, np.ascontiguousarray(steps).ravel()
        q.near, q.far = AU_RANGE
        q.first, q.last = 0, len(self.mjd)
        return q

    def path(self, q, u):
        """Map pixels (east, north) from the field centre on every night."""
        u, out = np.ascontiguousarray(u, float), np.empty((len(self.mjd), 2))
        library().path(ct.byref(q), u.ctypes.data, out.ctypes.data)
        return out

    def jacobian(self, ray, ref, orbit):
        q = self.problem(ray, ref)
        return np.stack([(self.path(q, orbit+d)-self.path(q, orbit-d))/(2*s) for s, d in zip(STEP, np.diag(STEP))], -1)

    def nights(self, q, u):
        """psi and phi of every night along an orbit."""
        u, psi, phi = np.ascontiguousarray(u, float), np.empty(len(self.mjd)), np.empty(len(self.mjd))
        library().nights(ct.byref(q), u.ctypes.data, psi.ctypes.data, phi.ctypes.data)
        return psi, phi

    def fit(self, season, path, dist):
        """Orbit of a peak without line-of-sight speed. Returns its frame, epoch, six numbers and largest error in pixels."""
        from common import orbits as O

        nights = self.seasons[season]
        ref = float(self.mjd[nights].mean())
        middle = path.mean(0)*PIX/O.ARC  # nearly the direction from the Sun
        towards = np.array([*middle, 1.]) @ self.frame
        ray = O.basis(np.degrees(np.arctan2(towards[1], towards[0])), np.degrees(np.arcsin(towards[2]/np.linalg.norm(towards))))
        orbit, q = np.array([0., 0., 1/dist, 0., 0., 0.]), self.problem(ray, ref)
        for _ in range(4):
            J = self.jacobian(ray, ref, orbit)[nights][:, :, :5].reshape(-1, 5)
            left = (path - self.path(q, orbit)[nights]).ravel()
            orbit[:5] += np.linalg.lstsq(J*LOOSE[:5], left, rcond=1e-9)[0]*LOOSE[:5]
        return ray, ref, orbit, float(np.abs(path-self.path(q, orbit)[nights]).max())

    def refine(self, ray, ref, orbit, nights, matrix):
        """Climb to the peak of one season, without changing the line-of-sight speed. The detector's paths are coarser."""
        scale = np.diag(LOOSE)[:, :5]
        q = self.problem(ray, ref, orbit, np.diag(LOOSE))
        q.first, q.last = nights[0], nights[-1]+1
        directions = np.zeros((6, 6))
        directions[:5, :5] = _scaled_steps(scale.T @ matrix @ scale)
        u = np.zeros(6)
        score = library().climb(ct.byref(q), u.ctypes.data, directions.ctypes.data)
        return score, orbit + LOOSE*u

    def follow(self, season, peak, normals, keep=40, widen=2.):
        """Best orbit over both seasons among those the peak allows."""
        path = np.asarray(peak["path"])
        ray, ref, orbit, miss = self.fit(season, path, peak["dist"])
        nights = self.seasons[season]
        phi = self.nights(self.problem(ray, ref), orbit)[1]
        J = self.jacobian(ray, ref, orbit)
        alone, orbit = self.refine(ray, ref, orbit, nights, precision(J[nights], phi[nights], 5.))
        T = _allowed(precision(J[nights], phi[nights], peak["score"])/widen**2)
        q = self.problem(ray, ref, orbit, T)
        both = _scaled_steps(T.T @ precision(J, np.where(phi > 0, phi, np.median(phi[nights])), 5.) @ T)
        best = np.empty(6)
        total = library().search(ct.byref(q), normals.ctypes.data, len(normals), keep, both.ctypes.data, best.ctypes.data)
        psi, phi = self.nights(q, best)
        there = self.seasons[1-season]
        other = psi[there].sum()/np.sqrt(phi[there].sum()) if phi[there].any() else 0.
        return dict(total=total, alone=alone, other=float(other), miss=miss, path=self.path(q, best), psi=psi, phi=phi, orbit=orbit + T @ best, start=orbit)


def _allowed(matrix):
    """From unit normal numbers to orbit steps, for this inverse covariance and the loose prior."""
    values, axes = np.linalg.eigh(matrix*LOOSE*LOOSE[:, None] + np.eye(6))
    return LOOSE[:, None]*axes/np.sqrt(values)


def _scaled_steps(matrix):
    """Six directions along which the score falls alike."""
    values, axes = np.linalg.eigh(matrix)
    return np.ascontiguousarray((axes/np.sqrt(np.maximum(values, 1e-2))).T)


def steady(psi, phi, flux_spread=.25):
    """The single-season search's checks of a peak: enough nights, not one night only, and an even brightness."""
    ok = phi > 0
    n = int(ok.sum())
    if n < 5:
        return False
    psi, phi = psi[ok], phi[ok]
    sn = psi/np.sqrt(phi)
    top = np.argmax(sn)
    rest = (psi.sum()-psi[top])/np.sqrt(phi.sum()-phi[top])
    flux = psi.sum()/phi.sum()
    chisq = np.sum((sn-flux*np.sqrt(phi))**2/(1+(flux_spread*flux)**2*phi))
    return bool(rest >= 2.5 and chisq <= chi2.isf(.001, n-1))
