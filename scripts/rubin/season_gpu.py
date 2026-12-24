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
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts.common.rubin_orbit import AS, MASSES

HERE = Path(__file__).resolve().parent
MOST = 15           # nights of a track used in the fit
WORK = 1.5e9        # track-detection tests in one GPU call, about a second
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
    return lib


def _run(kernel: str, threads: int, buffers: list[np.ndarray], write: set[int]) -> None:
    if any(not b.flags.c_contiguous for b in buffers):
        raise ValueError("GPU buffers must be contiguous")
    n = len(buffers)
    status = _library().so_run(kernel.encode(), ct.c_uint32(threads), n, (ct.c_void_p * n)(*(b.ctypes.data for b in buffers)),
                               (ct.c_uint64 * n)(*(b.nbytes for b in buffers)), (ct.c_int * n)(*(i in write for i in range(n))))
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


def _params(count: int, detections: int, rule: Rule) -> np.ndarray:
    return np.array([(count, detections, MASSES.sum(), rule.sigma / AS, (rule.floor / AS) ** 2, rule.reach ** 2, rule.match ** 2,
                      rule.per_dof, 0)], PARAMS)


def reach(track: np.ndarray, pts: np.ndarray, dets: np.ndarray, rule: Rule = SEASONS) -> tuple[np.ndarray, np.ndarray]:
    """Detections in each track's strip: offsets (one more than tracks) and indices, ascending within a track."""
    step = max(1, int(WORK // max(1, len(dets))))
    counts, found = [np.zeros(1, "u4")], [np.empty(0, "u4")]
    for lo in range(0, len(track), step):
        part = track[lo:lo + step]
        count, start, none = np.zeros(len(part), "u4"), np.zeros(len(part), "u4"), np.zeros(1, "u4")
        fixed = [part, pts, dets, _params(len(part), len(dets), rule)]
        _run("reach", len(part), [*fixed, start, count, none, np.array([0], "u4")], {5})
        start[1:] = np.cumsum(count)[:-1]
        out = np.zeros(max(1, int(count.sum())), "u4")
        _run("reach", len(part), [*fixed, start, count, out, np.array([1], "u4")], {5, 6})
        counts.append(count)
        found.append(out[:int(count.sum())])
    return np.cumsum(np.concatenate(counts), dtype="u4"), np.concatenate(found)


def settle(track: np.ndarray, pts: np.ndarray, rule: Rule = SEASONS) -> np.ndarray:
    """One orbit through all points of each track."""
    fits = np.zeros(len(track), FIT)
    if len(track):
        _run("settle", len(track), [track, pts, _params(len(track), 0, rule), fits], {3})
    return fits


def follow(track: np.ndarray, pts: np.ndarray, dets: np.ndarray, night: np.ndarray, further: int = 1, rule: Rule = SEASONS):
    """Fits through a track and one detection that hit at least `further` other nights: (track, detection, fit) arrays.
    dets must be sorted by night."""
    if np.any(np.diff(night.astype(np.int64)) < 0):
        raise ValueError("detections must be sorted by night")
    empty = np.empty(0, "u4"), np.empty(0, "u4"), np.empty(0, FIT)
    if not len(track) or not len(dets):
        return empty
    offset, near = reach(track, pts, dets, rule)
    owner = np.repeat(np.arange(len(track), dtype="u4"), np.diff(offset))
    got = [empty]
    for lo in range(0, len(near), JOBS):
        jobs = np.c_[owner[lo:lo + JOBS], np.arange(lo, min(lo + JOBS, len(near)), dtype="u4")].astype("u4")
        fits = np.zeros(len(jobs), FIT)
        _run("extend", len(jobs), [track, pts, dets, _params(len(track), len(dets), rule), night.astype("u4"), offset, near, jobs, fits], {8})
        ok = fits["nights"] >= further
        got.append((jobs[ok, 0], near[jobs[ok, 1]], fits[ok]))
    return tuple(np.concatenate(x) for x in zip(*got))
