"""The Metal steps of season_search (season_gpu.metal): mark asteroids, and follow short tracks into another season.

`asteroids` marks detections that move steadily, at an asteroid's speed, through three visits of one night.

A track of three nights barely fixes an orbit, so a season later it may be anywhere along a strip arcminutes long.
`follow` finds the detections in that strip, refits one bound orbit through the track and each of them, and returns
the fits that also hit further nights. Orbits move in the pull of the Sun and planets taken together at the barycentre:
good to a few hundredths of an arcsecond over a year beyond 30 AU (test_season_search.py).
"""
from __future__ import annotations

import ctypes as ct
import subprocess
import tempfile
import weakref
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts.common.rubin_orbit import AS, MASSES

HERE = Path(__file__).resolve().parent
MOST = 15           # nights of a track used in the fit
WORK = 1.5e9        # pairs of detections in one GPU call of `asteroids`, about 0.1 s
VISITS = 4e7        # nights looked at in one GPU call of `reach`, all tracks together
CELL = 240.0        # arcsec, smallest side of a night's cells
ROOM = 64           # detections in a track's strip kept in the first pass; avoids overflow retry launches
JOBS = 400_000      # fits in one GPU call
SPEEDS = (10.0, 200.0)  # arcsec per hour of an asteroid; an object at 25 AU stays below 6
HOURS = 1.0         # longest time between two detections of an asteroid's track
STRAIGHT = 0.6      # arcsec, how far a third detection may lie from the line of two


@dataclass(frozen=True)
class Rule:
    sigma: float = 0.14     # arcsec, one position on one axis
    floor: float = 20.0     # arcsec, widens the strip for the curvature its linear width leaves out
    reach: float = 4.0      # sigma, half-width of the strip
    match: float = 4.0      # sigma, for a further night
    per_dof: float = 4.0    # largest chi-square per degree of freedom, as in the season linker


SEASONS = Rule()
POINT = np.dtype([(k, "f4") for k in ("x", "y", "t", "ex", "ey", "ez")])
TRACK = np.dtype([("first", "u4"), ("count", "u4"), ("epoch", "f4"), ("state", "f4", 6)])
NIGHT = np.dtype([("middle", POINT)] + [(k, "f4") for k in ("x0", "y0", "cell", "span")] + [(k, "u4") for k in ("first", "columns", "rows", "id")])
FIT = np.dtype([("state", "f4", 6), ("chi", "f4"), ("nights", "u4"), ("match_chi", "f4"), ("hits", "u4", 8)])
PARAMS = np.dtype([("tracks", "u4"), ("detections", "u4")] + [(k, "f4") for k in (
    "mu", "sigma", "floor2", "reach2", "match2", "per_dof", "spare")])


@lru_cache(None)
def _library():
    with tempfile.TemporaryDirectory() as tmp:
        made = subprocess.run(["cc", "-O3", "-fobjc-arc", "-dynamiclib", "-framework", "Metal", "-framework", "Foundation",
                               str(HERE / "season_gpu.m"), "-o", f"{tmp}/so.dylib"], capture_output=True, text=True)
        if made.returncode:
            raise RuntimeError(f"season_gpu.m does not compile:\n{made.stderr}")
        lib = ct.CDLL(f"{tmp}/so.dylib")
    if lib.so_setup((HERE / "season_gpu.metal").read_bytes()):
        raise RuntimeError("no Metal GPU, or season_gpu.metal does not compile")
    lib.so_upload.argtypes = [ct.c_void_p, ct.c_uint64]
    lib.so_upload.restype = ct.c_void_p
    lib.so_release.argtypes = [ct.c_void_p]
    lib.so_release.restype = None
    return lib


class _Resident:
    """Immutable Metal input with the lifetime of its Python owner."""

    def __init__(self, data: np.ndarray):
        if not data.flags.c_contiguous or not data.nbytes:
            raise ValueError("resident inputs must be nonempty and contiguous")
        lib = _library()
        self.handle = lib.so_upload(data.ctypes.data, data.nbytes)
        if not self.handle:
            raise MemoryError(f"Metal could not allocate {data.nbytes} bytes")
        weakref.finalize(self, lib.so_release, self.handle)
        self.size = len(data)
        self.nbytes = data.nbytes

    def __len__(self):
        return self.size

    def __getstate__(self):
        raise TypeError("cannot serialize a Metal buffer handle")


def _run(kernel: str, threads: int, buffers: list[np.ndarray | _Resident], write: set[int]) -> None:
    resident = [isinstance(b, _Resident) for b in buffers]
    if any(not cached and not b.flags.c_contiguous for b, cached in zip(buffers, resident)):
        raise ValueError("GPU buffers must be contiguous")
    n = len(buffers)
    data = (ct.c_void_p * n)(*(b.handle if cached else b.ctypes.data for b, cached in zip(buffers, resident)))
    status = _library().so_run(kernel.encode(), ct.c_uint32(threads), n, data,
                               (ct.c_uint64 * n)(*(b.nbytes for b in buffers)), (ct.c_int * n)(*(i in write for i in range(n))),
                               (ct.c_int * n)(*resident))
    if status:
        raise RuntimeError(f"GPU kernel {kernel} failed ({status})")


def asteroids(xyz: np.ndarray, hours: np.ndarray) -> np.ndarray:
    """Marks detections of one night (unit vectors, hours) that move with two others like an asteroid."""
    n = len(hours)
    order = np.argsort(hours, kind="stable")
    h = hours[order] - hours.min() if n else hours
    seen = np.ascontiguousarray(np.c_[xyz[order], h], "f4")
    window = np.c_[np.searchsorted(h, h - HOURS), np.searchsorted(h, h + HOURS, "right")].astype("u4")
    speeds = np.array([(*(v / AS for v in SPEEDS), STRAIGHT / AS, n)], np.dtype([(k, "f4") for k in "abc"] + [("n", "u4")]))
    moving = np.zeros(n, bool)
    edges = np.r_[0, np.flatnonzero(np.diff((np.cumsum(window[:, 1] - window[:, 0].astype(np.int64)) // int(10 * WORK)))) + 1, n]
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi > lo:
            out = np.zeros(hi - lo, "u4")
            _run("asteroid", int(hi - lo), [seen, window, speeds, np.array([lo], "u4"), out], {4})
            moving[order[lo:hi]] = out > 0
    return moving


def points(xy: np.ndarray, t: np.ndarray, earth: np.ndarray) -> np.ndarray:
    """Positions in arcsec on the tangent plane, days, and the telescope in AU from the barycentre in the same frame."""
    out = np.empty(len(t), POINT)
    out["x"], out["y"], out["t"] = xy[:, 0] / AS, xy[:, 1] / AS, t
    out["ex"], out["ey"], out["ez"] = earth.T
    return out


def tracks(states: np.ndarray, epochs: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """One row per track; its points follow each other in the points array. States: x, y, u, v, g from the linker."""
    out = np.zeros(len(epochs), TRACK)
    out["count"], out["epoch"] = counts, epochs
    out["first"] = np.r_[0, np.cumsum(counts)[:-1]] if len(counts) else 0
    out["state"][:, :4], out["state"][:, 4] = states[:, :4] / AS, states[:, 4]
    return out


def _part(track: np.ndarray, pts: np.ndarray) -> list[np.ndarray]:
    """These tracks with only their own points: every buffer is copied to the GPU."""
    low, high = int(track["first"].min()), int((track["first"] + track["count"]).max())
    out = track.copy()
    out["first"] -= low
    return [out, pts[low:high]]


def _params(count: int, detections: int, rule: Rule) -> np.ndarray:
    return np.array([(count, detections, MASSES.sum(), rule.sigma / AS, (rule.floor / AS) ** 2, rule.reach ** 2, rule.match ** 2,
                      rule.per_dof, 0)], PARAMS)


def by_night(dets: np.ndarray, night: np.ndarray) -> list[np.ndarray]:
    """Detections sorted into cells of the sky, night by night: what `reach` searches. dets must be sorted by night."""
    ids, begin, k = np.unique(night, return_index=True, return_inverse=True)
    low, high = ({n: f.reduceat(dets[n].astype("f8"), begin) for n in POINT.names} for f in (np.minimum, np.maximum))
    wide, tall = high["x"] - low["x"], high["y"] - low["y"]
    out = np.zeros(len(ids), NIGHT)
    for n in POINT.names:
        out["middle"][n] = (low[n] + high[n]) / 2
    # Larger cells for sparse nights, so that there are never many more cells than detections.
    out["cell"] = np.maximum(CELL / AS, np.maximum(np.sqrt(wide * tall / np.bincount(k)) / 2, np.maximum(wide, tall) / 1000))
    out["x0"], out["y0"], out["span"], out["id"] = low["x"], low["y"], (high["t"] - low["t"]) / 2, ids
    out["columns"], out["rows"] = (np.floor(v / out["cell"]) + 1 for v in (wide, tall))
    size = out["columns"].astype("i8") * out["rows"] + 1
    out["first"] = np.cumsum(size) - size
    column, row = (np.clip(np.floor((dets[v] - out[f"{v}0"][k]) / out["cell"][k]), 0, out[n][k] - 1.0).astype("i8") for v, n in (("x", "columns"), ("y", "rows")))
    cell = out["first"][k] + row * out["columns"][k] + column
    item = np.argsort(cell, kind="stable").astype("u4")
    start = np.r_[0, np.cumsum(np.bincount(cell, minlength=size.sum()))][:-1].astype("u4")
    return [dets[item], out, start, item]


class FieldIndex:
    """A fixed catalogue for repeated calls to follow. Rebuild after any shift or row removal."""

    def __init__(self, dets: np.ndarray, night: np.ndarray):
        if len(dets) != len(night) or np.any(night[1:] < night[:-1]):
            raise ValueError("need one sorted night per detection")
        self.dets, self.night = dets, night
        self.grid = [_Resident(a) for a in by_night(dets, night)]
        self.points = _Resident(dets)
        self.ids = _Resident(night.astype("u4", copy=False))


def reach(track: np.ndarray, pts: np.ndarray, index: list[np.ndarray] | list[_Resident], rule: Rule = SEASONS, own: np.ndarray | None = None,
          least: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Detections in each track's strip outside its `own` nights: offsets (one more than tracks) and indices, ascending within
    a track. None for a track with detections on fewer than `least` nights. index: from by_night."""
    placed, nights, start, item = index
    own = np.zeros((len(track), 0), "u4") if own is None else own.astype("u4", copy=False)
    want = np.array([len(nights), own.shape[1], least], "u4")

    def run(which: np.ndarray, offset: np.ndarray, room: int, size: int) -> tuple[np.ndarray, np.ndarray]:
        count, out = np.zeros(len(which), "u4"), np.zeros(max(1, size), "u4")
        nights_of = own[which] if own.size else np.zeros((1, 1), "u4")
        _run("reach", len(which), [*_part(track[which], pts), placed, _params(len(which), len(placed), rule), offset.astype("u4"), count, out,
                                   np.array([room], "u4"), nights, start, item, nights_of, want], {5, 6})
        return count, out

    step = max(1, int(VISITS // len(nights)))
    counts = [np.zeros(1, "u4")]
    chunks = []
    over_ids = []
    over_cnts = []
    for lo in range(0, len(track), step):
        which = np.arange(lo, min(lo + step, len(track)))
        count, out = run(which, np.arange(len(which)) * ROOM, ROOM, len(which) * ROOM)
        counts.append(count)
        if not count.any():
            continue
        fits = count <= ROOM
        over = ~fits
        if over.any():
            over_ids.append(which[over])
            over_cnts.append(count[over])
        chunks.append((which, count, out, fits))
    retry_data = None
    retry_off = 0
    if over_ids:
        all_over = np.concatenate(over_ids)
        all_cnts = np.concatenate(over_cnts)
        total_size = int(all_cnts.sum())
        retry_data = run(all_over, np.r_[0, np.cumsum(all_cnts)[:-1]], 2 ** 32 - 1, total_size)[1][:total_size]
    found = [np.empty(0, "u4")]
    for which, count, out, fits in chunks:
        near = np.zeros(int(count.sum()), "u4")
        some = fits & (count > 0)
        inside = np.repeat(fits, count)
        near[inside] = out.reshape(-1, ROOM)[some][np.arange(ROOM) < count[some, None]]
        if (~fits).any():
            size = int(count[~fits].sum())
            near[~inside] = retry_data[retry_off:retry_off + size]
            retry_off += size
        owner = np.repeat(np.arange(len(which), dtype="u8"), count) << np.uint64(32)
        found.append(np.sort(owner | near).astype("u4"))
    return np.cumsum(np.concatenate(counts), dtype="u4"), np.concatenate(found)


def settle(track: np.ndarray, pts: np.ndarray, rule: Rule = SEASONS) -> np.ndarray:
    """One orbit through all points of each track."""
    fits = np.zeros(len(track), FIT)
    if len(track):
        _run("settle", len(track), [track, pts, _params(len(track), 0, rule), fits], {3})
    return fits


DENSE_STRIP = 4096


def _exposures(dets, night, near, owner):
    """One group per track, night and exact observation geometry."""
    d = dets[near]
    keys = (owner, night[near], d["t"], d["ex"], d["ey"], d["ez"])
    order = np.lexsort((d["x"], *reversed(keys)))
    change = np.zeros(len(order) - 1, bool)
    for key in keys:
        col = key[order]
        change |= col[1:] != col[:-1]
    first = np.r_[0, np.flatnonzero(change) + 1, len(order)].astype("u4")
    samples = np.empty(len(order), [("x", "f4"), ("y", "f4"), ("row", "u4")])
    samples["x"], samples["y"], samples["row"] = d["x"][order], d["y"][order], near[order]
    return first, samples


def follow(track: np.ndarray, pts: np.ndarray, dets: np.ndarray, night: np.ndarray, further: int = 1, rule: Rule = SEASONS,
           own: np.ndarray | None = None, index: list[np.ndarray] | FieldIndex | None = None):
    """Fits through a track and one detection that hit at least `further` other nights: (track, detection, fit) arrays.
    dets must be sorted by night. own: nights of each track (one row per track) in which it is not followed.
    index: use by_night for a CPU index or FieldIndex to keep the fixed catalogue on Metal."""
    if isinstance(index, FieldIndex):
        if dets is not index.dets or night is not index.night:
            raise ValueError("field index belongs to a different catalogue")
        catalogue, dates = dets, night
        dets, night, index = index.points, index.ids, index.grid
    else:
        if np.any(night[1:] < night[:-1]):
            raise ValueError("detections must be sorted by night")
        night = night.astype("u4", copy=False)
        catalogue, dates = dets, night
    empty = np.empty(0, "u4"), np.empty(0, "u4"), np.empty(0, FIT)
    if not len(track) or not len(dets):
        return empty
    offset, near = reach(track, pts, index or by_night(dets, night), rule, own, further + 1)
    if not len(near):
        return empty
    owner = np.repeat(np.arange(len(track), dtype="u4"), np.diff(offset))
    got = [empty]
    groups = None
    for lo in range(0, len(near), JOBS):
        jobs = np.arange(lo, min(lo + JOBS, len(near)))
        a, b = owner[jobs[0]], owner[jobs[-1]] + 1      # tracks of these jobs, and the detections near them
        n0, n1 = offset[a], offset[b]
        fits = np.zeros(len(jobs), FIT)
        kernel, extra = "extend", []
        starts = offset[a:b + 1] - n0
        if np.diff(starts).max() >= DENSE_STRIP:
            if groups is None:
                groups = _exposures(catalogue, dates, near, owner)
            first, samples = groups
            starts = np.searchsorted(first, offset[a:b + 1]).astype("u4")
            lo_g, hi_g = starts[0], starts[-1]
            starts = starts - lo_g
            extra = [first[lo_g:hi_g + 1] - n0, samples[n0:n1]]
            kernel = "extend_exposures"
        _run(kernel, len(jobs), [*_part(track[a:b], pts), dets, _params(b - a, len(dets), rule), night, starts, near[n0:n1],
                                 np.c_[owner[jobs] - a, jobs - n0].astype("u4"), fits, *extra], {8})
        ok = fits["nights"] >= further
        got.append((owner[jobs[ok]], near[jobs[ok]], fits[ok]))
    return tuple(np.concatenate(x) for x in zip(*got))
